import numpy as np
import os


def generate_water_box_pdb(filename: str, n_waters: int = 100, box_size: float = 30.0):
    with open(filename, 'w') as f:
        f.write("REMARK   Generated test water box\n")
        f.write(f"CRYST1{box_size:9.3f}{box_size:9.3f}{box_size:9.3f}  90.00  90.00  90.00 P 1           1\n")
        
        atom_index = 1
        res_index = 1
        
        for i in range(n_waters):
            x = np.random.uniform(0, box_size)
            y = np.random.uniform(0, box_size)
            z = np.random.uniform(0, box_size)
            
            f.write(f"ATOM  {atom_index:5d}  O   HOH W{res_index:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           O\n")
            atom_index += 1
            
            f.write(f"ATOM  {atom_index:5d}  H1  HOH W{res_index:4d}    {x+0.958:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           H\n")
            atom_index += 1
            
            f.write(f"ATOM  {atom_index:5d}  H2  HOH W{res_index:4d}    {x-0.239:8.3f}{y+0.928:8.3f}{z:8.3f}  1.00  0.00           H\n")
            atom_index += 1
            
            res_index += 1
        
        f.write("END\n")
    
    return atom_index - 1


def generate_dcd_trajectory(pdb_file: str, dcd_file: str, n_frames: int = 50, dt: float = 1.0, box_size: float = 30.0, diffusion_coeff: float = 0.1):
    with open(pdb_file, 'r') as f:
        lines = f.readlines()
    
    positions = []
    elements = []
    
    for line in lines:
        if line.startswith('ATOM'):
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            element = line[76:78].strip()
            positions.append([x, y, z])
            elements.append(element)
    
    positions = np.array(positions, dtype=np.float32)
    n_atoms = len(positions)
    
    trajectory = [positions.copy()]
    current_pos = positions.copy()
    
    for frame in range(1, n_frames):
        displacement = np.random.normal(0, np.sqrt(2 * diffusion_coeff * dt), size=current_pos.shape)
        current_pos += displacement
        current_pos = current_pos % box_size
        trajectory.append(current_pos.copy())
    
    trajectory = np.array(trajectory, dtype=np.float32)
    
    with open(dcd_file, 'wb') as f:
        header = np.zeros(20, dtype=np.int32)
        header[0] = 84
        header[1] = n_frames
        header[2] = 1
        header[3] = n_frames
        header[4] = n_atoms
        header[5] = 0
        header[6] = 1
        header[7] = 0
        header[8] = 0
        header[9] = 0
        header[10] = 0
        header[11] = 0
        header[12] = 0
        header[13] = 0
        header[14] = 0
        header[15] = 0
        header[16] = 0
        header[17] = 0
        header[18] = 24
        header[19] = 84
        
        f.write(header.tobytes())
        
        title = b'Created by test data generator'
        title_len = len(title)
        f.write(np.array([title_len], dtype=np.int32).tobytes())
        f.write(title)
        padding = 4 - (title_len % 4) if title_len % 4 != 0 else 0
        f.write(b'\x00' * padding)
        f.write(np.array([title_len], dtype=np.int32).tobytes())
        
        for frame in range(n_frames):
            frame_data = trajectory[frame]
            
            box_data = np.array([box_size, box_size, box_size, 90.0, 90.0, 90.0], dtype=np.float64)
            f.write(np.array([48], dtype=np.int32).tobytes())
            f.write(box_data.tobytes())
            f.write(np.array([48], dtype=np.int32).tobytes())
            
            x_coords = frame_data[:, 0].astype(np.float32)
            f.write(np.array([n_atoms * 4], dtype=np.int32).tobytes())
            f.write(x_coords.tobytes())
            f.write(np.array([n_atoms * 4], dtype=np.int32).tobytes())
            
            y_coords = frame_data[:, 1].astype(np.float32)
            f.write(np.array([n_atoms * 4], dtype=np.int32).tobytes())
            f.write(y_coords.tobytes())
            f.write(np.array([n_atoms * 4], dtype=np.int32).tobytes())
            
            z_coords = frame_data[:, 2].astype(np.float32)
            f.write(np.array([n_atoms * 4], dtype=np.int32).tobytes())
            f.write(z_coords.tobytes())
            f.write(np.array([n_atoms * 4], dtype=np.int32).tobytes())
    
    return trajectory


def main():
    output_dir = "test_data"
    os.makedirs(output_dir, exist_ok=True)
    
    pdb_file = os.path.join(output_dir, "water_box.pdb")
    dcd_file = os.path.join(output_dir, "water_trajectory.dcd")
    
    print("正在生成测试 PDB 文件...")
    n_atoms = generate_water_box_pdb(pdb_file, n_waters=50, box_size=25.0)
    print(f"✅ 已生成 PDB 文件: {pdb_file}")
    print(f"   原子数: {n_atoms}")
    
    print("\n正在生成测试 DCD 轨迹文件...")
    trajectory = generate_dcd_trajectory(pdb_file, dcd_file, n_frames=50, dt=1.0, box_size=25.0, diffusion_coeff=0.05)
    print(f"✅ 已生成 DCD 轨迹文件: {dcd_file}")
    print(f"   帧数: {trajectory.shape[0]}")
    print(f"   每帧原子数: {trajectory.shape[1]}")
    
    print("\n🎉 测试数据生成完成！")
    print(f"\n使用方法:")
    print(f"  1. 运行 streamlit run app.py")
    print(f"  2. 上传 {pdb_file} 和 {dcd_file}")


if __name__ == "__main__":
    main()
