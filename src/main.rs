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
    let mut h: HashMap<u8, Pattern> = HashMap::new();
    for r in raw {
        let neigh_left = r - 1;
        let neigh_right = r + 1;
        if !h.contains_key(&r) {
            let pattern = Pattern {
                id: r,
                apr_times: 1,
                neigh_left,
                neigh_right,
            };
            h.insert(r, pattern);
        }
        else if let Some(vl) = h.get_mut(&r) {
            vl.apr_times += 1;
            vl.neigh_left = neigh_left;
            vl.neigh_right = neigh_right;
        }
    }
    Memorized { db: h }
}

fn main() {
    let raw = b"abcdefghijklmnopqrstuvwxyz";  
    percept(raw.to_vec()); 
}