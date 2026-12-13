        // The adapter supplies the same 3 filterbanks and 38 row-major
        // tensors to the existing band compression and shape checks.
        let tensor = |i: usize| -> Result<(Vec<usize>, Vec<f32>)> {
            let bytes = read_model_file(&dir.join(format!("{i}.bin")), 16 << 20)?;
            let rows = u32::from_le_bytes(bytes[0..4].try_into()?) as usize;
            let cols = u32::from_le_bytes(bytes[4..8].try_into()?) as usize;
            let shape = if cols == 0 { vec![rows] } else { vec![rows, cols] };
            let data: Vec<f32> = bytes[8..].chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
            anyhow::ensure!(shape.iter().product::<usize>() == data.len());
            Ok((shape, data))
        };
        let bank = |i| -> Result<_> {
            let (dims, data) = tensor(i)?;
            Ok((dims[0], dims[1], data))
        };
        let fbs = [bank(0)?, bank(1)?, bank(2)?];
