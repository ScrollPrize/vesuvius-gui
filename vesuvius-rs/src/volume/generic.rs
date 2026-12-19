use super::{DrawingConfig, Image, PaintVolume, VoxelVolume};

// Default area-paint loop for volumes that do not want to provide a specific PaintVolume implementation.
pub trait AutoPaintVolume {
    /// Factory for another instance of this volume. The panes render tiles on
    /// worker threads and each thread needs its own instance (some volume state
    /// is thread-local), so `PaintVolume::shared` routes here.
    fn shared_volume(&self) -> super::VolumeCons;
}

impl<T: VoxelVolume + AutoPaintVolume> PaintVolume for T {
    fn paint(
        &self,
        xyz: [i32; 3],
        u_coord: usize,
        v_coord: usize,
        plane_coord: usize,
        width: usize,
        height: usize,
        _sfactor: u8,
        paint_zoom: u8,
        _config: &DrawingConfig,
        buffer: &mut Image,
    ) {
        let fi32 = _sfactor as f64;

        for im_v in 0..height {
            for im_u in 0..width {
                let im_rel_u = (im_u as i32 - width as i32 / 2) * paint_zoom as i32;
                let im_rel_v = (im_v as i32 - height as i32 / 2) * paint_zoom as i32;

                let mut uvw: [f64; 3] = [0.; 3];
                uvw[u_coord] = (xyz[u_coord] + im_rel_u) as f64 / fi32;
                uvw[v_coord] = (xyz[v_coord] + im_rel_v) as f64 / fi32;
                uvw[plane_coord] = (xyz[plane_coord]) as f64 / fi32;

                let v = self.get(uvw, _sfactor as i32);
                buffer.set_gray(im_u, im_v, v);
            }
        }
    }
    fn shared(&self) -> super::VolumeCons {
        self.shared_volume()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::{PaintVolume, VolumeCons, VoxelPaintVolume, VoxelVolume};

    struct Constant(u8);
    impl VoxelVolume for Constant {
        fn get(&self, _xyz: [f64; 3], _downsampling: i32) -> u8 {
            self.0
        }
    }
    impl AutoPaintVolume for Constant {
        fn shared_volume(&self) -> VolumeCons {
            let value = self.0;
            Box::new(move || Constant(value).into_volume())
        }
    }

    #[test]
    fn shared_rebuilds_the_volume() {
        let volume = Constant(7).into_volume();
        let cons = volume.shared();
        let rebuilt = cons();
        assert_eq!(rebuilt.get([0.0; 3], 1), 7);
    }
}
