use std::collections::HashMap;

#[derived(Debug)]
struct Memorized {
    views: HashMap<u8, PurviewLayer>,
}

struct PurviewLayer {
    id: u8,
    apr_times: usize,
    neigh_left: u8,
    neigh_right: u8,
}

fn percept(effect: Vec<u8>) -> Memorized {
    let mut views: HashMap<u8, PurviewLayer> = HashMap::new();
    for r in raw {
        let neigh_left = r - 1;
        let neigh_right = r + 1;
        if !h.contains_key(&r) {
            let pl = PurviewLayer {
                id: r,
                apr_times: 1,
                neigh_left,
                neigh_right,
            };
            h.insert(r, pl);
        }
        else if let Some(vl) = h.get_mut(&r) {
            vl.apr_times += 1;
            vl.neigh_left = neigh_left;
            vl.neigh_right = neigh_right;
        }
    }
    Memorized { views }
}

fn main() {
    let effect = b"abcdefghijklmnopqrstuvwxyz";  
    let views = percept(effect.to_vec()); 

    println!("views: {:?}", views);
}