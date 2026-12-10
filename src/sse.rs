/// Incremental Server-Sent Events (SSE) parser that handles arbitrary TCP chunk boundaries
/// (including split multi-byte UTF-8 sequences), `\r\n` and `\n` line endings, and multi-line
/// `data:` payloads.
#[derive(Debug, Default)]
pub struct SseParser {
    buffer: Vec<u8>,
    event_name: Option<String>,
    data_lines: Vec<String>,
}

/// A parsed SSE event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes from an HTTP chunk and returns all complete SSE events parsed so far.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<SseEvent> {
        self.buffer.extend_from_slice(bytes);
        self.drain_events()
    }

    /// Flushes any trailing buffered event at EOF.
    pub fn finish(&mut self) -> Option<SseEvent> {
        if !self.buffer.is_empty() {
            let mut raw = std::mem::take(&mut self.buffer);
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
            let line = String::from_utf8_lossy(&raw);
            self.process_line(&line);
        }
        self.flush_event()
    }

    fn drain_events(&mut self) -> Vec<SseEvent> {
        let mut events = Vec::new();
        while let Some(newline_idx) = self.buffer.iter().position(|&b| b == b'\n') {
            let mut raw_line: Vec<u8> = self.buffer.drain(..=newline_idx).collect();
            raw_line.pop(); // remove trailing b'\n'
            if raw_line.last() == Some(&b'\r') {
                raw_line.pop();
            }
            if raw_line.is_empty() {
                if let Some(ev) = self.flush_event() {
                    events.push(ev);
                }
            } else {
                let line = String::from_utf8_lossy(&raw_line);
                self.process_line(&line);
            }
        }
        events
    }

    fn process_line(&mut self, line: &str) {
        if line.starts_with(':') {
            // SSE comment / heartbeat
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => {
                self.event_name = Some(value.to_string());
            }
            "data" => {
                self.data_lines.push(value.to_string());
            }
            _ => {}
        }
    }

    fn flush_event(&mut self) -> Option<SseEvent> {
        if self.data_lines.is_empty() {
            self.event_name = None;
            return None;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        let event = self.event_name.take();
        Some(SseEvent { event, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_split_chunks_and_crlf() {
        let mut parser = SseParser::new();
        assert!(parser.push_bytes(b"event: content_block_").is_empty());
        let evs = parser.push_bytes(b"delta\r\ndata: {\"a\":1}\r\n\r\ndata: [DONE]\n\n");
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].event.as_deref(), Some("content_block_delta"));
        assert_eq!(evs[0].data, "{\"a\":1}");
        assert_eq!(evs[1].event, None);
        assert_eq!(evs[1].data, "[DONE]");
    }

    #[test]
    fn ignores_comments_and_joins_multiline_data() {
        let mut parser = SseParser::new();
        let evs = parser.push_bytes(b": keep-alive\ndata: line1\ndata: line2\n\n");
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].data, "line1\nline2");
    }

    #[test]
    fn preserves_multibyte_utf8_across_chunk_boundaries() {
        let mut parser = SseParser::new();
        // "🚀" is 4 UTF-8 bytes: [0xF0, 0x9F, 0x9A, 0x80]
        let payload = "data: hello 🚀\n\n".as_bytes();
        let split_at = payload.len() - 4; // splits right inside the 4-byte emoji
        assert!(parser.push_bytes(&payload[..split_at]).is_empty());
        let evs = parser.push_bytes(&payload[split_at..]);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].data, "hello 🚀");
    }
}
