use std::collections::HashMap;

const MIN_WORKING_MEMORY_SIZE: usize = 256;

#[derive(Debug)]
struct PurviewLayer {
    id: u8,
    apr_times: usize,
    neigh_left: u8,
    neigh_right: u8,
}

fn percept(effect: Vec<u8>) -> HashMap<u8, PurviewLayer> {
    let mut view: HashMap<u8, PurviewLayer> = HashMap::new();
    for r in effect {
        let neigh_left = r - 1;
        let neigh_right = r + 1;

        if !view.contains_key(&r) {
            let pl = PurviewLayer {
                id: r,
                apr_times: 1,
                neigh_left,
                neigh_right,
            };
            view.insert(r, pl);
        }
        else if let Some(vl) = view.get_mut(&r) {
            vl.apr_times += 1;
            vl.neigh_left = neigh_left;
            vl.neigh_right = neigh_right;
        }
    }
    view
}

fn working_memory_size(len: usize) -> usize {
    MIN_WORKING_MEMORY_SIZE
}

fn main() {
    let suffix = b" - language, a system of conventional spoken, manual (signed), or written symbols by means of which human beings, as members of a social group and participants in its culture, express themselves. The functions of language include communication, the expression of identity, play, imaginative expression, and emotional release.";
    let mut effect: Vec<u8> = (0u8..=255).collect();
    effect.extend_from_slice(suffix);
    let effects: Vec<Vec<u8>> = effect.chunks(
        working_memory_size(effect.len())
    )
    .map(
        |c| c.to_vec()
    ).collect();
    
    for eff in effects {
        let view = percept(eff);
    }
}