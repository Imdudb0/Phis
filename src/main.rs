use std::collections::HashMap;

struct Memorized {
    db: HashMap<u8, Pattern>,
}

struct Pattern {
    id: u8,
    apr_times: usize,
    neigh_left: u8,
    neigh_right: u8,
}

fn percept(raw: Vec<u8>) -> Memorized {
    let h: HashMap<u8, Pattern> = HashMap::new();
    for r in raw {
        if !h.contains_key(&r) {
            let pattern = Pattern {
                id: r,
                apr_times: 1,
                neigh_left: r - 1,
                neigh_right: r + 1
            };
            h.insert(r, pattern);
        }
        else if let Some((_, vl)) = raw.get_key_value(r as usize) {
            vl.apr_times += 1;
        }
    }
    Memorized { db: h }
}

fn main() {
    let raw = b"abcdefghijklmnopqrstuvwxyz";  
    percept(raw.to_vec()); 
}