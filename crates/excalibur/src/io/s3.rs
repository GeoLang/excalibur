use std::fmt;
use std::io;

use reqsign_aws_v4::{Credential, RequestSigner, StaticCredentialProvider};
use reqsign_core::{Context, Signer};
use reqsign_crypto_aws_lc_rs::AwsLcCryptoProvider;
use reqwest::Url;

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

fn is_yes(name: &str, value: &str) -> io::Result<bool> {
    match value.to_ascii_uppercase().as_str() {
        "YES" | "TRUE" | "ON" | "1" => Ok(true),
        "NO" | "FALSE" | "OFF" | "0" => Ok(false),
        _ => Err(invalid(format!("{name} is {value}, not YES or NO"))),
    }
}

impl S3Options {
    pub fn from_environment() -> io::Result<S3Options> {
        S3Options::from_variables(|name| std::env::var(name).ok())
    }

    pub fn from_variables(variable: impl Fn(&str) -> Option<String>) -> io::Result<S3Options> {
        let variable = |name: &str| variable(name).filter(|value| !value.is_empty());
        let flag = |name: &str| {
            let value = variable(name);
            value.map(|value| is_yes(name, &value)).transpose()
        };
        let access = if flag("AWS_NO_SIGN_REQUEST")? == Some(true) {
            S3Access::Public
        } else {
            let needed = |name: &str| {
                variable(name).ok_or_else(|| {
                    invalid(format!(
                        "{name} is not set, public buckets need AWS_NO_SIGN_REQUEST=YES"
                    ))
                })
            };
            S3Access::Signed(S3Credentials {
                access_key_id: needed("AWS_ACCESS_KEY_ID")?,
                secret_access_key: needed("AWS_SECRET_ACCESS_KEY")?,
                session_token: variable("AWS_SESSION_TOKEN"),
            })
        };
        let region = variable("AWS_REGION").or_else(|| variable("AWS_DEFAULT_REGION"));
        let region = region.unwrap_or_else(|| "us-east-1".into());
        let endpoint = variable("AWS_S3_ENDPOINT");
        let endpoint = endpoint.unwrap_or_else(|| format!("s3.{region}.amazonaws.com"));
        let (scheme, host) = endpoint.split_once("://").unwrap_or(("https", &endpoint));
        let scheme = match flag("AWS_HTTPS")? {
            Some(true) => "https",
            Some(false) => "http",
            None => scheme,
        };
        Ok(S3Options {
            access,
            endpoint: format!("{scheme}://{host}"),
            region,
            is_bucket_in_host: flag("AWS_VIRTUAL_HOSTING")?.unwrap_or(false),
        })
    }

    pub(crate) fn url_of(&self, object: &str) -> io::Result<Url> {
        let (bucket, key) = object
            .split_once('/')
            .filter(|(bucket, key)| !bucket.is_empty() && !key.is_empty())
            .ok_or_else(|| invalid(format!("{object} is not a bucket and a key")))?;
        // urls lose the segments . and .. on the way to the server
        if key.split('/').any(|segment| matches!(segment, "." | "..")) {
            return Err(invalid(format!("the key {key} has a . or .. segment")));
        }
        let mut url = Url::parse(&self.endpoint).map_err(invalid)?;
        if self.is_bucket_in_host {
            let host = url.host_str().unwrap_or_default();
            let host = format!("{bucket}.{host}");
            url.set_host(Some(&host)).map_err(invalid)?;
        }
        let mut segments = url
            .path_segments_mut()
            .map_err(|()| invalid(format!("{} is not an S3 endpoint", self.endpoint)))?;
        segments.pop_if_empty();
        if !self.is_bucket_in_host {
            segments.push(bucket);
        }
        segments.extend(key.split('/'));
        drop(segments);
        Ok(url)
    }

    pub(crate) fn signer(&self) -> Option<Signer<Credential>> {
        let S3Access::Signed(credentials) = &self.access else {
            return None;
        };
        let mut provider = StaticCredentialProvider::new(
            &credentials.access_key_id,
            &credentials.secret_access_key,
        );
        if let Some(token) = &credentials.session_token {
            provider = provider.with_session_token(token);
        }
        Some(Signer::new(
            Context::new().with_crypto(AwsLcCryptoProvider::new()),
            provider,
            RequestSigner::new("s3", &self.region),
        ))
    }
}

pub(crate) fn object_of(address: &str) -> Option<&str> {
    let prefixes = ["s3://", "/vsis3/"];
    prefixes.iter().find_map(|p| address.strip_prefix(p))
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
            let url = options(&variables).unwrap().url_of(object).unwrap();
            assert_eq!(url.as_str(), expected);
        }
    }

    #[test]
    fn addresses_without_a_key_are_refused() {
        for object in ["", "b", "b/", "/a.jp2", "b/../a.jp2"] {
            assert!(options(&[]).unwrap().url_of(object).is_err(), "{object}");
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
}
