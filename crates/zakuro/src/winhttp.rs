//! downloads thru windows' own HTTP client, for when there's no curl around, wine being the usual suspect

use std::ffi::c_void;
use std::ptr::{null, null_mut};

use windows_sys::Win32::Networking::WinHttp::*;

/// a WinHTTP handle that closes itself
struct Handle(*mut c_void);

impl Handle {
    fn new(raw: *mut c_void, doing: &str) -> Result<Handle, String> {
        if raw.is_null() { Err(failed(doing)) } else { Ok(Handle(raw)) }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // safe bc it's a handle WinHTTP gave out and nobody closed yet
        unsafe { WinHttpCloseHandle(self.0) };
    }
}

/// what went wrong, windows keeps no text for these but the number googles well
fn failed(doing: &str) -> String {
    format!("{doing} failed, WinHTTP error {}", std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

/// an https url's host, port and path
fn split(url: &str) -> Option<(&str, u16, String)> {
    let rest = url.strip_prefix("https://")?;
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    let (host, port) = match host.split_once(':') {
        Some((host, port)) => (host, port.parse().ok()?),
        None => (host, 443),
    };
    (!host.is_empty()).then(|| (host, port, format!("/{path}")))
}

/// gets url, handing over the bytes as they come, an error from take ends it there
pub fn get(url: &str, take: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
    let (host, port, path) = split(url).ok_or_else(|| format!("{url} is no https address"))?;
    let (agent, host, verb, path) = (wide("Zakuro"), wide(host), wide("GET"), wide(&path));
    // safe bc every string ends in a zero and outlives the calls, and the handles close after the ones made from them
    unsafe {
        let session = WinHttpOpen(agent.as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, null(), null(), 0);
        let session = Handle::new(session, "opening a session")?;
        // names, connecting, sending and waiting for more, in ms
        WinHttpSetTimeouts(session.0, 20_000, 20_000, 30_000, 60_000);
        let connection = Handle::new(WinHttpConnect(session.0, host.as_ptr(), port, 0), "connecting")?;
        let request = WinHttpOpenRequest(connection.0, verb.as_ptr(), path.as_ptr(), null(), null(), null(), WINHTTP_FLAG_SECURE);
        let request = Handle::new(request, "asking")?;
        if WinHttpSendRequest(request.0, null(), 0, null(), 0, 0, 0) == 0 {
            return Err(failed("asking"));
        }
        if WinHttpReceiveResponse(request.0, null_mut()) == 0 {
            return Err(failed("waiting for an answer"));
        }
        let (mut status, mut size) = (0u32, size_of::<u32>() as u32);
        let query = WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER;
        if WinHttpQueryHeaders(request.0, query, null(), (&raw mut status).cast(), &mut size, null_mut()) == 0 {
            return Err(failed("reading the answer"));
        }
        if status != 200 {
            return Err(format!("the server answered {status}"));
        }
        let mut buffer = vec![0u8; 1 << 16];
        loop {
            let mut read = 0;
            if WinHttpReadData(request.0, buffer.as_mut_ptr().cast(), buffer.len() as u32, &mut read) == 0 {
                return Err(failed("downloading"));
            }
            if read == 0 {
                return Ok(());
            }
            take(&buffer[..read as usize])?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_splits_into_what_winhttp_wants() {
        assert_eq!(split("https://ziglang.org/download/x.txt"), Some(("ziglang.org", 443, "/download/x.txt".to_owned())));
        assert_eq!(split("https://a.b:8443"), Some(("a.b", 8443, "/".to_owned())));
        assert_eq!(split("http://a.b/c"), None);
        assert_eq!(split("https:///c"), None);
    }
}
