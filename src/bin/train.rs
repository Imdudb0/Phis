use sharp::{model::Model, theta::Theta};

fn main() -> std::io::Result<()> {
    Model::new(Theta::prior(1)).save("out/sharp.phis")
}