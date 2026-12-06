use std::collections::HashMap;

struct Memorized {
    db: HashMap<u8, Pattern>,
}

struct Pattern {
    id: u8,
    apr_times: usize,
}

fn percept(raw: Vec<u8>) -> Memorized {
    let h: HashMap<u8, Pattern> = HashMap::new();
    for r in raw {
        let pattern = Pattern {
            id: r,
            apr_times: 
        };
        if !h.keys().contains(&r) {
            h.insert(r);
        }
        pattern.apr_times += 1;
    }
}

fn main() {
    let raw = b"abcdefghijklmnopqrstuvwxyz";  
    percept(raw); 
}