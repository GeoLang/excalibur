use std::fmt;
use std::io;

use reqsign_azure_storage::{AddressingStyle, RequestSigner, StaticCredentialProvider};
use reqsign_core::Signer;
use reqwest::Url;

use super::cloud::{self, CloudSigner, Request, Variables};
use super::remote::invalid;

#[derive(Clone)]
pub enum AzureAccess {
    AccountKey(String),
    SasToken(String),
    Public,
}

impl fmt::Debug for AzureAccess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            AzureAccess::AccountKey(_) => "AccountKey(..)",
            AzureAccess::SasToken(_) => "SasToken(..)",
            AzureAccess::Public => "Public",
        })
    }
}

#[derive(Debug, Clone)]
pub struct AzureOptions {
    pub access: AzureAccess,
    pub account: String,
    pub endpoint: String,
}

impl AzureOptions {
    pub fn from_variables(variable: impl Fn(&str) -> Option<String>) -> io::Result<AzureOptions> {
        let variables = Variables(variable);
        let account = variables.needed("AZURE_STORAGE_ACCOUNT")?;
        let key = variables.get("AZURE_STORAGE_KEY");
        let key = key.or_else(|| variables.get("AZURE_STORAGE_ACCESS_KEY"));
        let token = variables.get("AZURE_STORAGE_SAS_TOKEN");
        let access = match (variables.flag("AZURE_NO_SIGN_REQUEST")?, key, token) {
            (Some(true), _, _) => AzureAccess::Public,
            (_, Some(key), _) => AzureAccess::AccountKey(key),
            (_, None, Some(token)) => AzureAccess::SasToken(token),
            (_, None, None) => {
                return Err(invalid(
                    "AZURE_STORAGE_KEY or AZURE_STORAGE_SAS_TOKEN is not set, \
                     public containers need AZURE_NO_SIGN_REQUEST=YES",
                ));
            }
        };
        let endpoint = variables.get("CPL_AZURE_ENDPOINT");
        Ok(AzureOptions {
            access,
            endpoint: endpoint
                .unwrap_or_else(|| format!("https://{account}.blob.core.windows.net")),
            account,
        })
    }

    pub(super) fn request_for(&self, object: &str) -> io::Result<Request> {
        cloud::bucket_and_key(object)?;
        let mut url = Url::parse(&self.endpoint).map_err(invalid)?;
        let first_segment = url.path_segments().and_then(|mut segments| segments.next());
        let style = match first_segment == Some(self.account.as_str()) {
            true => AddressingStyle::PathStyle,
            false => AddressingStyle::HostStyle,
        };
        cloud::append(&mut url, object)?;
        let signer = match &self.access {
            AzureAccess::AccountKey(key) => Some(CloudSigner::Azure(Signer::new(
                cloud::signing_context(),
                StaticCredentialProvider::new_shared_key(&self.account, key),
                RequestSigner::new().with_addressing_style(style),
            ))),
            AzureAccess::SasToken(token) => {
                url.set_query(Some(token.trim_start_matches('?')));
                None
            }
            AzureAccess::Public => None,
        };
        Ok(Request { url, signer })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(variables: &[(&str, &str)]) -> io::Result<AzureOptions> {
        AzureOptions::from_variables(|name| {
            let found = variables.iter().find(|(n, _)| *n == name);
            found.map(|(_, value)| value.to_string())
        })
    }

    const ACCOUNT: (&str, &str) = ("AZURE_STORAGE_ACCOUNT", "me");
    const KEY: (&str, &str) = ("AZURE_STORAGE_KEY", "c2VjcmV0");
    const TOKEN: (&str, &str) = ("AZURE_STORAGE_SAS_TOKEN", "?sv=2021&sig=a%2Bb%3D");

    #[test]
    fn addresses_become_urls_of_the_account() {
        let azurite = ("CPL_AZURE_ENDPOINT", "http://127.0.0.1:10000/me");
        for (variables, is_signed, expected) in [
            (
                vec![KEY],
                true,
                "https://me.blob.core.windows.net/c/d/a%20b.jp2",
            ),
            (
                vec![KEY, azurite],
                true,
                "http://127.0.0.1:10000/me/c/d/a%20b.jp2",
            ),
            (
                vec![TOKEN],
                false,
                "https://me.blob.core.windows.net/c/d/a%20b.jp2?sv=2021&sig=a%2Bb%3D",
            ),
            (
                vec![("AZURE_NO_SIGN_REQUEST", "YES"), KEY],
                false,
                "https://me.blob.core.windows.net/c/d/a%20b.jp2",
            ),
        ] {
            let variables = [variables, vec![ACCOUNT]].concat();
            let request = options(&variables).unwrap().request_for("c/d/a b.jp2");
            let request = request.unwrap();
            assert_eq!(request.url.as_str(), expected);
            assert_eq!(request.signer.is_some(), is_signed, "{expected}");
        }
    }

    #[test]
    fn missing_variables_are_named_in_the_error() {
        for (variables, name) in [(vec![KEY], ACCOUNT.0), (vec![ACCOUNT], KEY.0)] {
            let error = options(&variables).unwrap_err().to_string();
            assert!(error.contains(name), "{error}");
        }
    }

    #[test]
    fn debug_output_has_no_secrets() {
        for secret in [KEY, TOKEN] {
            let text = format!("{:?}", options(&[ACCOUNT, secret]).unwrap());
            assert!(!text.contains(secret.1), "{text}");
        }
    }
}
