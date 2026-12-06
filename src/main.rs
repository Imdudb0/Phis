use std::collections::HashMap;

struct Memorized {
    pattern: 
}

struct Pattern {
    ids: Vec<u8>,
}

fn percept(raw: Vec<u8>) -> Memorized {
    let mut ids: Vec<u8> = Vec::new();
    let pattern: HashMap<u8, _> = HashMap::new();
    for r in raw {
        if !ids.contains(&r) {
            ids.push(r);
        }
        pattern.apr_times += 1;
    }
}

fn main() {
    let raw = b"abcdefghijklmnopqrstuvwxyz";  
    percept(raw); 
}