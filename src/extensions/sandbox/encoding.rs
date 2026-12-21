//! Output encoding and truncation helpers shared between [`crate::sandbox::ShellTool`]
//! and user `!command` execution.
//!
//! # Windows encoding
//!
//! (SKIP ON FIRST READ — this module is platform-specific Win32 FFI for
//! decoding ANSI code page output. The logic is straightforward:
//! try UTF-8 first, fall back to `MultiByteToWideChar` with the system
//! code page. The FFI declarations at the bottom of the
//! `#[cfg(target_os = "windows")]` block are direct Windows API bindings
//! and rarely need modification.)

/// Maximum output bytes returned to the model or user.
/// Prevents a single command from flooding the conversation context.
pub const MAX_OUTPUT_BYTES: usize = 100_000;

// ── Decode stdout ────────────────────────────────────────────────────────────

/// Decode a child process's stdout or stderr, preserving valid UTF-8.
///
/// Windows tries the system ANSI code page for invalid UTF-8. If conversion
/// fails, or on other platforms, [`String::from_utf8_lossy`] replaces invalid
/// sequences with the Unicode replacement character.
pub fn decode_stdout(bytes: &[u8]) -> String {
    #[cfg(target_os = "windows")]
    {
        match std::str::from_utf8(bytes) {
            Ok(text) => text.to_owned(),
            Err(_) => decode_windows_ansi(bytes),
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        String::from_utf8_lossy(bytes).into_owned()
    }
}

/// Decode nonempty output that failed UTF-8 validation. Fall back to lossy
/// UTF-8 if the input exceeds Win32 limits or conversion fails.
#[cfg(target_os = "windows")]
fn decode_windows_ansi(bytes: &[u8]) -> String {
    // A wrapped negative length can tell Win32 to scan for a NUL beyond the slice.
    let Ok(byte_count) = i32::try_from(bytes.len()) else {
        return String::from_utf8_lossy(bytes).into_owned();
    };
    // SAFETY: The nonempty input lives through both calls and its exact length
    // fits in a positive Win32 int. The size query uses a null output with zero
    // capacity. The second call writes to a distinct, initialized buffer of
    // exactly the reported number of UTF-16 units.
    #[allow(unsafe_code, reason = "Win32 ANSI conversion requires raw buffers")]
    unsafe {
        let acp = GetACP();
        // CP 65001 IS UTF-8 — if the system already uses UTF-8, just
        // replace invalid sequences (shouldn't happen since from_utf8 failed).
        if acp == 65001 {
            return String::from_utf8_lossy(bytes).into_owned();
        }
        // Determine how many UTF-16 code units we need.
        let wide_len = MultiByteToWideChar(
            acp,
            0,
            bytes.as_ptr() as *const i8,
            byte_count,
            std::ptr::null_mut(),
            0,
        );
        if wide_len <= 0 {
            tracing::warn!(
                byte_len = bytes.len(),
                "Failed to determine UTF-16 buffer size for ANSI code page decode; falling back to lossy UTF-8"
            );
            return String::from_utf8_lossy(bytes).into_owned();
        }
        let mut wide: Vec<u16> = vec![0; wide_len as usize];
        let written = MultiByteToWideChar(
            acp,
            0,
            bytes.as_ptr() as *const i8,
            byte_count,
            wide.as_mut_ptr(),
            wide_len,
        );
        if written <= 0 {
            tracing::warn!(
                byte_len = bytes.len(),
                "ANSI code page conversion failed; falling back to lossy UTF-8"
            );
            return String::from_utf8_lossy(bytes).into_owned();
        }
        wide.truncate(written as usize);
        String::from_utf16_lossy(&wide)
    }
}

#[cfg(target_os = "windows")]
#[allow(unsafe_code, reason = "Win32 declarations for the ANSI fallback")]
unsafe extern "system" {
    /// Read the active Windows ANSI code page.
    fn GetACP() -> u32;
    /// Query the output size or convert a bounded input to UTF-16 units.
    fn MultiByteToWideChar(
        Codepage: u32,
        dwFlags: u32,
        lpMultiByteStr: *const i8,
        cbMultiByte: i32,
        lpWideCharStr: *mut u16,
        cchWideChar: i32,
    ) -> i32;
}

// ── Truncate output ──────────────────────────────────────────────────────────

/// Truncate a string at `max` bytes, preserving a valid UTF-8 boundary.
///
/// Uses [`crate::util::floor_char_boundary`] (MSRV-compatible stand-in for
/// [`str::floor_char_boundary`], stable since Rust 1.91) to find the
/// nearest character boundary at or below `max`, ensuring the result is
/// always valid UTF-8. Appends a `"…\n[output truncated at {max} bytes]"`
/// suffix when truncation occurs.
pub fn truncate_output(s: &str, max: usize) -> String {
    if s.len() <= max {
        s.to_string()
    } else {
        let boundary = crate::util::floor_char_boundary(s, max);
        format!("{}…\n[output truncated at {max} bytes]", &s[..boundary])
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── decode_stdout ──────────────────────────────────────────────

    #[test]
    fn test_decode_empty() {
        assert_eq!(decode_stdout(b""), "");
    }

    #[test]
    fn test_decode_ascii() {
        assert_eq!(decode_stdout(b"hello world"), "hello world");
    }

    #[test]
    fn test_decode_valid_utf8() {
        assert_eq!(decode_stdout("你好世界".as_bytes()), "你好世界");
    }

    /// Invalid UTF-8 must still yield text on both ANSI and UTF-8 systems.
    #[test]
    fn invalid_utf8_keeps_nonempty_output() {
        let result = decode_stdout(&[0xFF, 0xFE, 0xFD]);
        assert!(!result.is_empty());
    }

    // ── truncate_output ────────────────────────────────────────────

    #[test]
    fn test_truncate_under_max() {
        assert_eq!(truncate_output("hello", 100), "hello");
    }

    #[test]
    fn test_truncate_over_max() {
        let result = truncate_output("hello world", 5);
        assert!(result.starts_with("hello"));
        assert!(result.contains("[output truncated at 5 bytes]"));
    }

    #[test]
    fn test_truncate_char_boundary() {
        // "你好" = 6 bytes (3 per char). max=4 should truncate to 3 bytes → "你"
        let result = truncate_output("你好", 4);
        assert!(result.starts_with('你'));
        assert!(!result.starts_with("你好"));
        assert!(result.contains("[output truncated at 4 bytes]"));
    }

    #[test]
    fn test_truncate_exactly_at_max() {
        assert_eq!(truncate_output("abcde", 5), "abcde");
    }

    #[test]
    fn test_truncate_empty() {
        assert_eq!(truncate_output("", 10), "");
    }
}
