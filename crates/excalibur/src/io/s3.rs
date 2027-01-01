use std::fmt;
use std::io;

use reqsign_aws_v4::{Credential, RequestSigner, StaticCredentialProvider};
use reqsign_core::Signer;
use reqwest::Url;

use super::cloud::{self, CloudSigner, Request, Variables};
use super::remote::invalid;

#[derive(Clone)]
pub struct S3Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

impl fmt::Debug for S3Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("S3Credentials(..)")
    }
}

#[derive(Debug, Clone)]
pub enum S3Access {
    Signed(S3Credentials),
    Public,
}

#[derive(Debug, Clone)]
pub struct S3Options {
    pub access: S3Access,
    pub region: String,
    pub endpoint: String,
    pub is_bucket_in_host: bool,
}

impl S3Options {
    pub fn from_variables(variable: impl Fn(&str) -> Option<String>) -> io::Result<S3Options> {
        let variables = Variables(variable);
        let access = access(&variables, "AWS")?;
        let region = variables.get("AWS_REGION");
        let region = region.or_else(|| variables.get("AWS_DEFAULT_REGION"));
        let region = region.unwrap_or_else(|| "us-east-1".into());
        let endpoint = variables.get("AWS_S3_ENDPOINT");
        let endpoint = endpoint.unwrap_or_else(|| format!("s3.{region}.amazonaws.com"));
        let (scheme, host) = endpoint.split_once("://").unwrap_or(("https", &endpoint));
        let scheme = match variables.flag("AWS_HTTPS")? {
            Some(true) => "https",
            Some(false) => "http",
            None => scheme,
        };
        Ok(S3Options {
            access,
            endpoint: format!("{scheme}://{host}"),
            region,
            is_bucket_in_host: variables.flag("AWS_VIRTUAL_HOSTING")?.unwrap_or(false),
        })
    }

    pub fn google_from_variables(
        variable: impl Fn(&str) -> Option<String>,
    ) -> io::Result<S3Options> {
        let variables = Variables(variable);
        let endpoint = variables.get("CPL_GS_ENDPOINT");
        Ok(S3Options {
            access: access(&variables, "GS")?,
            region: "auto".into(),
            endpoint: endpoint.unwrap_or_else(|| "https://storage.googleapis.com".into()),
            is_bucket_in_host: false,
        })
    }

    pub(super) fn request_for(&self, object: &str) -> io::Result<Request> {
        let (bucket, key) = cloud::bucket_and_key(object)?;
        let mut url = Url::parse(&self.endpoint).map_err(invalid)?;
        if self.is_bucket_in_host {
            let host = url.host_str().unwrap_or_default();
            let host = format!("{bucket}.{host}");
            url.set_host(Some(&host)).map_err(invalid)?;
            cloud::append(&mut url, key)?;
        } else {
            cloud::append(&mut url, object)?;
        }
        let signer = match &self.access {
            S3Access::Signed(credentials) => Some(CloudSigner::S3(self.signer(credentials))),
            S3Access::Public => None,
        };
        Ok(Request { url, signer })
    }

    fn signer(&self, credentials: &S3Credentials) -> Signer<Credential> {
        let mut provider = StaticCredentialProvider::new(
            &credentials.access_key_id,
            &credentials.secret_access_key,
        );
        if let Some(token) = &credentials.session_token {
            provider = provider.with_session_token(token);
        }
        let signer = RequestSigner::new("s3", &self.region);
        Signer::new(cloud::signing_context(), provider, signer)
    }
}

fn access<F: Fn(&str) -> Option<String>>(
    variables: &Variables<F>,
    prefix: &str,
) -> io::Result<S3Access> {
    let public = format!("{prefix}_NO_SIGN_REQUEST");
    if variables.flag(&public)? == Some(true) {
        return Ok(S3Access::Public);
    }
    let needed = |name: &str| {
        let value = variables.needed(&format!("{prefix}_{name}"));
        value.map_err(|e| invalid(format!("{e}, public buckets need {public}=YES")))
    };
    Ok(S3Access::Signed(S3Credentials {
        access_key_id: needed("ACCESS_KEY_ID")?,
        secret_access_key: needed("SECRET_ACCESS_KEY")?,
        session_token: variables.get(&format!("{prefix}_SESSION_TOKEN")),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(variables: &[(&str, &str)]) -> io::Result<S3Options> {
        let keys = [
            ("AWS_ACCESS_KEY_ID", "key"),
            ("AWS_SECRET_ACCESS_KEY", "secret"),
        ];
        S3Options::from_variables(|name| {
            let mut all = variables.iter().chain(&keys);
            all.find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
        })
    }

    #[test]
    fn addresses_become_urls_of_the_endpoint() {
        let minio = ("AWS_S3_ENDPOINT", "localhost:9000");
        let aws = "amazonaws.com";
        for (variables, object, expected) in [
            (
                vec![],
                "b/a.jp2",
                format!("https://s3.us-east-1.{aws}/b/a.jp2"),
            ),
            (
                vec![("AWS_DEFAULT_REGION", "eu-west-1")],
                "b/c/a.jp2",
                format!("https://s3.eu-west-1.{aws}/b/c/a.jp2"),
            ),
            (
                vec![("AWS_REGION", "ca-central-1"), ("AWS_DEFAULT_REGION", "x")],
                "b/a.jp2",
                format!("https://s3.ca-central-1.{aws}/b/a.jp2"),
            ),
            (
                vec![("AWS_VIRTUAL_HOSTING", "TRUE")],
                "b/a.jp2",
                format!("https://b.s3.us-east-1.{aws}/a.jp2"),
            ),
            (
                vec![minio],
                "b/a.jp2",
                "https://localhost:9000/b/a.jp2".into(),
            ),
            (
                vec![minio, ("AWS_HTTPS", "NO")],
                "b/a.jp2",
                "http://localhost:9000/b/a.jp2".into(),
            ),
            (
                vec![("AWS_S3_ENDPOINT", "http://localhost:9000/")],
                "b/a b?c#d%20.jp2",
                "http://localhost:9000/b/a%20b%3Fc%23d%2520.jp2".into(),
            ),
        ] {
            let request = options(&variables).unwrap().request_for(object).unwrap();
            assert_eq!(request.url.as_str(), expected);
        }
    }

    #[test]
    fn addresses_without_a_key_are_refused() {
        for object in ["", "b", "b/", "/a.jp2", "b/../a.jp2"] {
            assert!(
                options(&[]).unwrap().request_for(object).is_err(),
                "{object}"
            );
        }
    }

    #[test]
    fn wrong_variables_are_named_in_the_error() {
        for (name, value) in [
            ("AWS_ACCESS_KEY_ID", ""),
            ("AWS_SECRET_ACCESS_KEY", ""),
            ("AWS_HTTPS", "maybe"),
        ] {
            let error = options(&[(name, value)]).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn debug_output_has_no_credentials() {
        let options = options(&[("AWS_SESSION_TOKEN", "token")]).unwrap();
        let text = format!("{options:?}");
        for secret in ["key", "secret", "token"] {
            assert!(!text.contains(secret), "{text}");
        }
    }

    #[test]
    fn google_uses_its_own_keys_and_address() {
        let google = |variables: &[(&str, &str)]| {
            S3Options::google_from_variables(|name| {
                let found = variables.iter().find(|(n, _)| *n == name);
                found.map(|(_, value)| value.to_string())
            })
        };
        let keys = [
            ("GS_ACCESS_KEY_ID", "id"),
            ("GS_SECRET_ACCESS_KEY", "secret"),
        ];
        let options = google(&keys).unwrap();
        let url = options.request_for("b/a.jp2").unwrap().url;
        assert_eq!(url.as_str(), "https://storage.googleapis.com/b/a.jp2");
        assert_eq!(options.region, "auto");
        let error = google(&[("AWS_ACCESS_KEY_ID", "id")]).unwrap_err();
        assert!(error.to_string().contains("GS_ACCESS_KEY_ID"), "{error}");
    }
}
