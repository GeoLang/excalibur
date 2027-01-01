use std::io;

use http::HeaderValue;
use http::request::Parts;
use reqsign_core::{Context, Signer};
use reqsign_crypto_aws_lc_rs::AwsLcCryptoProvider;
use reqwest::Url;

use super::azure::AzureOptions;
use super::remote::{RemoteOptions, invalid};
use super::s3::S3Options;

#[derive(Clone, Copy)]
enum Service {
    S3,
    Google,
    Azure,
}

const PREFIXES: [(&str, Service); 6] = [
    ("s3://", Service::S3),
    ("/vsis3/", Service::S3),
    ("gs://", Service::Google),
    ("/vsigs/", Service::Google),
    ("az://", Service::Azure),
    ("/vsiaz/", Service::Azure),
];

fn object_of(address: &str) -> Option<(Service, &str)> {
    let object = |&(prefix, service)| Some((service, address.strip_prefix(prefix)?));
    PREFIXES.iter().find_map(object)
}

#[derive(Debug)]
pub(super) enum CloudSigner {
    S3(Signer<reqsign_aws_v4::Credential>),
    Azure(Signer<reqsign_azure_storage::Credential>),
}

impl CloudSigner {
    pub(super) async fn sign(&self, request: &mut Parts) -> reqsign_core::Result<()> {
        match self {
            CloudSigner::S3(signer) => signer.sign(request, None).await,
            CloudSigner::Azure(signer) => {
                let version = HeaderValue::from_static("2021-12-02");
                request.headers.insert("x-ms-version", version);
                signer.sign(request, None).await
            }
        }
    }
}

pub(super) fn signing_context() -> Context {
    Context::new().with_crypto(AwsLcCryptoProvider::new())
}

pub(super) struct Request {
    pub(super) url: Url,
    pub(super) signer: Option<CloudSigner>,
}

pub(super) fn request_for(address: &str, options: &RemoteOptions) -> io::Result<Request> {
    let Some((service, object)) = object_of(address) else {
        return Ok(Request {
            url: Url::parse(address).map_err(invalid)?,
            signer: None,
        });
    };
    let missing = |field: &str| invalid(format!("RemoteOptions::{field} is not set"));
    match service {
        Service::S3 => {
            let s3 = options.s3.as_ref().ok_or_else(|| missing("s3"))?;
            s3.request_for(object)
        }
        Service::Google => {
            let google = options.google.as_ref().ok_or_else(|| missing("google"))?;
            google.request_for(object)
        }
        Service::Azure => {
            let azure = options.azure.as_ref().ok_or_else(|| missing("azure"))?;
            azure.request_for(object)
        }
    }
}

impl RemoteOptions {
    pub fn read_environment_for(&mut self, address: &str) -> io::Result<()> {
        let variable = |name: &str| std::env::var(name).ok();
        match object_of(address) {
            Some((Service::S3, _)) => self.s3 = Some(S3Options::from_variables(variable)?),
            Some((Service::Google, _)) => {
                self.google = Some(S3Options::google_from_variables(variable)?);
            }
            Some((Service::Azure, _)) => self.azure = Some(AzureOptions::from_variables(variable)?),
            None => {}
        }
        Ok(())
    }
}

pub(super) fn bucket_and_key(object: &str) -> io::Result<(&str, &str)> {
    let (bucket, key) = object
        .split_once('/')
        .filter(|(bucket, key)| !bucket.is_empty() && !key.is_empty())
        .ok_or_else(|| invalid(format!("{object} is not a bucket and a key")))?;
    // urls lose the segments . and .. on the way to the server
    if object.split('/').any(|part| matches!(part, "." | "..")) {
        return Err(invalid(format!("{object} has a . or .. segment")));
    }
    Ok((bucket, key))
}

pub(super) fn append(url: &mut Url, path: &str) -> io::Result<()> {
    let not_an_endpoint = invalid(format!("{url} is not an endpoint"));
    let mut segments = url.path_segments_mut().map_err(|()| not_an_endpoint)?;
    segments.pop_if_empty().extend(path.split('/'));
    Ok(())
}

pub(super) struct Variables<F>(pub(super) F);

impl<F: Fn(&str) -> Option<String>> Variables<F> {
    pub(super) fn get(&self, name: &str) -> Option<String> {
        (self.0)(name).filter(|value| !value.is_empty())
    }

    pub(super) fn needed(&self, name: &str) -> io::Result<String> {
        self.get(name)
            .ok_or_else(|| invalid(format!("{name} is not set")))
    }

    pub(super) fn flag(&self, name: &str) -> io::Result<Option<bool>> {
        let Some(value) = self.get(name) else {
            return Ok(None);
        };
        match value.to_ascii_uppercase().as_str() {
            "YES" | "TRUE" | "ON" | "1" => Ok(Some(true)),
            "NO" | "FALSE" | "OFF" | "0" => Ok(Some(false)),
            _ => Err(invalid(format!("{name} is {value}, not YES or NO"))),
        }
    }
}
