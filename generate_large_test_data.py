import numpy as np
import os
import time
import argparse


def generate_water_box_pdb(filename: str, n_waters: int = 1000, box_size: float = 50.0):
    print(f"正在生成 PDB 文件: {filename}")
    print(f"  水分子数: {n_waters}")
    print(f"  原子总数: {n_waters * 3}")
    
    start_time = time.time()
    
    with open(filename, 'w') as f:
        f.write("REMARK   Generated large test water box\n")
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
    
    elapsed = time.time() - start_time
    file_size = os.path.getsize(filename)
    print(f"✅ PDB 文件生成完成")
    print(f"  文件大小: {file_size / 1024 / 1024:.2f} MB")
    print(f"  耗时: {elapsed:.2f} 秒")
    
    return atom_index - 1


def generate_large_dcd_trajectory(pdb_file: str, dcd_file: str, n_frames: int = 1000, 
                                   dt: float = 1.0, box_size: float = 50.0, 
                                   diffusion_coeff: float = 0.05):
    print(f"\n正在生成 DCD 轨迹文件: {dcd_file}")
    print(f"  帧数: {n_frames}")
    print(f"  时间步长: {dt} ps")
    print(f"  总模拟时间: {n_frames * dt:.1f} ps")
    
    start_time = time.time()
    
    with open(pdb_file, 'r') as f:
        lines = f.readlines()
    
    positions = []
    
    for line in lines:
        if line.startswith('ATOM'):
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            positions.append([x, y, z])
    
    positions = np.array(positions, dtype=np.float32)
    n_atoms = len(positions)
    
    print(f"  原子数: {n_atoms}")
    estimated_size = n_frames * n_atoms * 4 * 3 / 1024 / 1024
    print(f"  预计文件大小: {estimated_size:.2f} MB")
    
    trajectory = [positions.copy()]
    current_pos = positions.copy()
    
    print("  正在生成轨迹...")
    for frame in range(1, n_frames):
        displacement = np.random.normal(0, np.sqrt(2 * diffusion_coeff * dt), size=current_pos.shape)
        current_pos += displacement
        current_pos = current_pos % box_size
        trajectory.append(current_pos.copy())
        
        if frame % 100 == 0:
            progress = frame / n_frames * 100
            print(f"    进度: {progress:.1f}% ({frame}/{n_frames})")
    
    trajectory = np.array(trajectory, dtype=np.float32)
    
    print("  正在写入 DCD 文件...")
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
        
        title = b'Created by large test data generator'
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
            
            if (frame + 1) % 200 == 0:
                progress = (frame + 1) / n_frames * 100
                print(f"    写入进度: {progress:.1f}% ({frame + 1}/{n_frames})")
    
    elapsed = time.time() - start_time
    file_size = os.path.getsize(dcd_file)
    print(f"✅ DCD 轨迹文件生成完成")
    print(f"  文件大小: {file_size / 1024 / 1024:.2f} MB")
    print(f"  耗时: {elapsed:.2f} 秒")
    
    return trajectory


def main():
    parser = argparse.ArgumentParser(description='生成大文件测试数据')
    parser.add_argument('--mode', type=str, default='medium', 
                       choices=['small', 'medium', 'large', 'xlarge'],
                       help='测试数据规模: small(快速测试), medium(中等), large(大文件), xlarge(超大文件)')
    args = parser.parse_args()
    
    output_dir = "test_data"
    os.makedirs(output_dir, exist_ok=True)
    
    configs = {
        'small': {
            'n_waters': 100,
            'n_frames': 50,
            'box_size': 25.0,
            'description': '小文件测试 (~10MB DCD)'
        },
        'medium': {
            'n_waters': 500,
            'n_frames': 200,
            'box_size': 40.0,
            'description': '中等文件测试 (~100MB DCD)'
        },
        'large': {
            'n_waters': 2000,
            'n_frames': 500,
            'box_size': 60.0,
            'description': '大文件测试 (~1GB DCD)'
        },
        'xlarge': {
            'n_waters': 5000,
            'n_frames': 1000,
            'box_size': 80.0,
            'description': '超大文件测试 (~5GB DCD)'
        }
    }
    
    config = configs[args.mode]
    
    print("=" * 60)
    print(f"生成测试数据模式: {args.mode}")
    print(f"描述: {config['description']}")
    print("=" * 60)
    
    pdb_file = os.path.join(output_dir, f"water_box_{args.mode}.pdb")
    dcd_file = os.path.join(output_dir, f"water_trajectory_{args.mode}.dcd")
    
    n_atoms = generate_water_box_pdb(pdb_file, n_waters=config['n_waters'], box_size=config['box_size'])
    trajectory = generate_large_dcd_trajectory(
        pdb_file, dcd_file, 
        n_frames=config['n_frames'], 
        box_size=config['box_size']
    )
    
    print("\n" + "=" * 60)
    print("🎉 测试数据生成完成！")
    print("=" * 60)
    print(f"\n文件位置:")
    print(f"  PDB: {pdb_file}")
    print(f"  DCD: {dcd_file}")
    print(f"\n使用方法:")
    print(f"  1. 运行 streamlit run app.py")
    print(f"  2. 上传上述两个文件")
    print(f"  3. 在 MSD 分析标签页测试异步计算功能")


if __name__ == "__main__":
    main()
