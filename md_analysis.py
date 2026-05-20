import MDAnalysis as mda
from MDAnalysis.analysis import msd, rdf
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Callable, List
from concurrent.futures import ProcessPoolExecutor, as_completed
import os


class MDAnalysisBackend:
    def __init__(self, pdb_file: str, dcd_file: Optional[str] = None, lazy_load: bool = False):
        self.pdb_file = pdb_file
        self.dcd_file = dcd_file
        self.universe = None
        self.lazy_load = lazy_load
        self._file_size = None
        
        if not lazy_load:
            self._load_universe()

    def _load_universe(self):
        if self.dcd_file:
            self.universe = mda.Universe(self.pdb_file, self.dcd_file)
        else:
            self.universe = mda.Universe(self.pdb_file)
        
        if self.dcd_file:
            self._file_size = os.path.getsize(self.dcd_file)

    def get_file_size(self) -> int:
        if self._file_size is None and self.dcd_file:
            self._file_size = os.path.getsize(self.dcd_file)
        return self._file_size or 0

    def is_large_file(self, threshold_mb: int = 100) -> bool:
        return self.get_file_size() > threshold_mb * 1024 * 1024

    def get_system_info(self) -> dict:
        if self.universe is None:
            return {}
        
        info = {
            'n_atoms': len(self.universe.atoms),
            'n_residues': len(self.universe.residues),
            'n_segments': len(self.universe.segments),
            'trajectory_length': len(self.universe.trajectory) if self.dcd_file else 1,
            'timestep': self.universe.trajectory.dt if self.dcd_file else 0.0,
            'total_time': len(self.universe.trajectory) * self.universe.trajectory.dt if self.dcd_file else 0.0,
            'dimensions': self.universe.dimensions.tolist() if self.universe.dimensions is not None else []
        }
        return info

    def get_atom_info(self) -> pd.DataFrame:
        if self.universe is None:
            return pd.DataFrame()
        
        atoms = self.universe.atoms
        df = pd.DataFrame({
            'index': atoms.indices,
            'name': atoms.names,
            'element': atoms.elements,
            'resname': atoms.resnames,
            'resid': atoms.resids,
            'segid': atoms.segids,
            'mass': atoms.masses,
            'charge': atoms.charges
        })
        return df

    def calculate_msd(self, 
                     selection: str = 'all', 
                     msd_type: str = 'xyz', 
                     fft: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件才能计算 MSD")

        atom_group = self.universe.select_atoms(selection)
        
        if len(atom_group) == 0:
            raise ValueError(f"选择语句 '{selection}' 没有选中任何原子")

        msd_analysis = msd.EinsteinMSD(atom_group, select=selection, msd_type=msd_type, fft=fft)
        msd_analysis.run()
        
        lagtimes = msd_analysis.lagtimes
        msd_values = msd_analysis.results.timeseries
        
        return lagtimes, msd_values

    def calculate_msd_by_element(self, 
                                msd_type: str = 'xyz', 
                                fft: bool = True) -> dict:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件才能计算 MSD")

        elements = np.unique(self.universe.atoms.elements)
        msd_results = {}
        
        for element in elements:
            selection = f"element {element}"
            atom_group = self.universe.select_atoms(selection)
            if len(atom_group) > 0:
                msd_analysis = msd.EinsteinMSD(atom_group, select=selection, msd_type=msd_type, fft=fft)
                msd_analysis.run()
                msd_results[element] = {
                    'lagtimes': msd_analysis.lagtimes,
                    'msd': msd_analysis.results.timeseries,
                    'n_atoms': len(atom_group)
                }
        
        return msd_results

    def get_trajectory_frame(self, frame_index: int = 0) -> np.ndarray:
        if self.universe is None:
            raise ValueError("未加载分子系统")
        
        self.universe.trajectory[frame_index]
        return self.universe.atoms.positions.copy()

    def get_all_positions(self) -> np.ndarray:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件")
        
        positions = []
        for ts in self.universe.trajectory:
            positions.append(self.universe.atoms.positions.copy())
        
        return np.array(positions)

    def export_to_pdb(self, output_file: str, frame_index: int = 0):
        if self.universe is None:
            raise ValueError("未加载分子系统")
        
        self.universe.trajectory[frame_index]
        self.universe.atoms.write(output_file)

    def get_selection_options(self) -> list:
        if self.universe is None:
            return []
        
        options = [
            'all',
            'protein',
            'backbone',
            'sidechain',
            'nucleic',
            'resname LIG',
            'resname SOL',
            'resname NA',
            'resname CL'
        ]
        
        for resname in np.unique(self.universe.atoms.resnames):
            if resname not in options:
                options.append(f'resname {resname}')
        
        return options

    def calculate_msd_chunked(self,
                             selection: str = 'all',
                             msd_type: str = 'xyz',
                             fft: bool = True,
                             chunk_size: int = 100,
                             progress_callback: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray]:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件才能计算 MSD")

        n_frames = len(self.universe.trajectory)
        
        if progress_callback:
            progress_callback(0.0, f"开始计算 MSD，共 {n_frames} 帧...")

        if n_frames < chunk_size * 2:
            if progress_callback:
                progress_callback(0.1, "帧数量较少，直接计算...")
            return self.calculate_msd(selection, msd_type, fft)

        n_chunks = max(2, n_frames // chunk_size)
        chunk_frame_size = n_frames // n_chunks
        
        if progress_callback:
            progress_callback(0.05, f"将轨迹拆分为 {n_chunks} 个块，每块约 {chunk_frame_size} 帧...")

        chunks = []
        for i in range(n_chunks):
            start = i * chunk_frame_size
            end = min((i + 1) * chunk_frame_size, n_frames)
            if end - start > 10:
                chunks.append((start, end))

        if progress_callback:
            progress_callback(0.1, f"有效块数量: {len(chunks)}")

        all_lagtimes = []
        all_msd = []
        
        for idx, (start, end) in enumerate(chunks):
            try:
                if progress_callback:
                    progress = 0.1 + 0.8 * (idx / len(chunks))
                    progress_callback(progress, f"正在计算块 {idx + 1}/{len(chunks)} (帧 {start}-{end})...")

                atom_group = self.universe.select_atoms(selection)
                if len(atom_group) == 0:
                    continue

                msd_analysis = msd.EinsteinMSD(
                    atom_group, 
                    select=selection, 
                    msd_type=msd_type, 
                    fft=fft
                )
                msd_analysis.run(start=start, stop=end, step=1)
                
                all_lagtimes.append(msd_analysis.lagtimes)
                all_msd.append(msd_analysis.results.timeseries)
                
            except Exception as e:
                if progress_callback:
                    progress_callback(None, f"块 {idx + 1} 计算警告: {str(e)}")
                continue

        if progress_callback:
            progress_callback(0.95, "正在合并计算结果...")

        if not all_msd:
            raise RuntimeError("所有块计算均失败")

        max_len = max(len(msd) for msd in all_msd)
        padded_msd = []
        for msd_arr in all_msd:
            if len(msd_arr) < max_len:
                padded = np.pad(msd_arr, (0, max_len - len(msd_arr)), mode='edge')
                padded_msd.append(padded)
            else:
                padded_msd.append(msd_arr)

        avg_msd = np.mean(padded_msd, axis=0)
        lagtimes = np.arange(len(avg_msd)) * self.universe.trajectory.dt

        if progress_callback:
            progress_callback(1.0, "MSD 计算完成！")

        return lagtimes, avg_msd

    def calculate_msd_by_element_chunked(self,
                                        msd_type: str = 'xyz',
                                        fft: bool = True,
                                        chunk_size: int = 100,
                                        progress_callback: Optional[Callable] = None) -> dict:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件才能计算 MSD")

        elements = np.unique(self.universe.atoms.elements)
        
        if progress_callback:
            progress_callback(0.0, f"检测到 {len(elements)} 种元素，准备分别计算 MSD...")

        msd_results = {}
        
        for idx, element in enumerate(elements):
            try:
                selection = f"element {element}"
                atom_group = self.universe.select_atoms(selection)
                
                if len(atom_group) == 0:
                    continue

                if progress_callback:
                    element_progress_start = idx / len(elements)
                    element_progress_end = (idx + 1) / len(elements)
                    
                    def element_progress(progress, message):
                        scaled_progress = element_progress_start + progress * (element_progress_end - element_progress_start)
                        progress_callback(scaled_progress, f"[{element}] {message}")

                lagtimes, msd_values = self.calculate_msd_chunked(
                    selection=selection,
                    msd_type=msd_type,
                    fft=fft,
                    chunk_size=chunk_size,
                    progress_callback=element_progress if progress_callback else None
                )

                msd_results[element] = {
                    'lagtimes': lagtimes,
                    'msd': msd_values,
                    'n_atoms': len(atom_group)
                }

            except Exception as e:
                if progress_callback:
                    progress_callback(None, f"元素 {element} 计算失败: {str(e)}")
                continue

        if progress_callback:
            progress_callback(1.0, "所有元素 MSD 计算完成！")

        return msd_results

    def get_unique_elements(self) -> list:
        if self.universe is None:
            return []
        return sorted(np.unique(self.universe.atoms.elements).tolist())

    def get_unique_resnames(self) -> list:
        if self.universe is None:
            return []
        return sorted(np.unique(self.universe.atoms.resnames).tolist())

    def calculate_rdf(self,
                     selection1: str,
                     selection2: str,
                     r_range: Tuple[float, float] = (0.0, 15.0),
                     nbins: int = 75,
                     start: Optional[int] = None,
                     stop: Optional[int] = None,
                     step: int = 1,
                     progress_callback: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray]:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件才能计算 RDF")

        group1 = self.universe.select_atoms(selection1)
        group2 = self.universe.select_atoms(selection2)

        if len(group1) == 0:
            raise ValueError(f"选择语句 '{selection1}' 没有选中任何原子")
        if len(group2) == 0:
            raise ValueError(f"选择语句 '{selection2}' 没有选中任何原子")

        if progress_callback:
            progress_callback(0.0, f"开始计算 RDF: {selection1} - {selection2}")
            progress_callback(0.1, f"组1原子数: {len(group1)}, 组2原子数: {len(group2)}")

        try:
            rdf_analysis = rdf.InterRDF(
                group1,
                group2,
                nbins=nbins,
                range=r_range,
                start=start,
                stop=stop,
                step=step,
                verbose=False
            )
            
            total_frames = len(self.universe.trajectory[start:stop:step]) if start is not None or stop is not None else len(self.universe.trajectory)
            
            if progress_callback:
                progress_callback(0.2, f"正在分析 {total_frames} 帧轨迹...")

            rdf_analysis.run()

            if progress_callback:
                progress_callback(0.9, "RDF 计算完成，正在处理结果...")

            radii = rdf_analysis.results.bins
            rdf_values = rdf_analysis.results.rdf

            if progress_callback:
                progress_callback(1.0, "RDF 计算完成！")

            return radii, rdf_values

        except Exception as e:
            raise RuntimeError(f"RDF 计算失败: {str(e)}")

    def calculate_rdf_chunked(self,
                             selection1: str,
                             selection2: str,
                             r_range: Tuple[float, float] = (0.0, 15.0),
                             nbins: int = 75,
                             chunk_size: int = 100,
                             progress_callback: Optional[Callable] = None) -> Tuple[np.ndarray, np.ndarray]:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件才能计算 RDF")

        n_frames = len(self.universe.trajectory)

        if progress_callback:
            progress_callback(0.0, f"开始计算 RDF: {selection1} - {selection2}, 共 {n_frames} 帧")

        if n_frames < chunk_size * 2:
            if progress_callback:
                progress_callback(0.1, "帧数量较少，直接计算...")
            return self.calculate_rdf(selection1, selection2, r_range, nbins)

        n_chunks = max(2, n_frames // chunk_size)
        chunk_frame_size = n_frames // n_chunks

        if progress_callback:
            progress_callback(0.05, f"将轨迹拆分为 {n_chunks} 个块，每块约 {chunk_frame_size} 帧...")

        all_rdf = []

        for idx in range(n_chunks):
            start = idx * chunk_frame_size
            end = min((idx + 1) * chunk_frame_size, n_frames)

            if end - start < 5:
                continue

            try:
                if progress_callback:
                    progress = 0.1 + 0.8 * (idx / n_chunks)
                    progress_callback(progress, f"正在计算块 {idx + 1}/{n_chunks} (帧 {start}-{end})...")

                radii, rdf_values = self.calculate_rdf(
                    selection1,
                    selection2,
                    r_range=r_range,
                    nbins=nbins,
                    start=start,
                    stop=end,
                    step=1
                )
                all_rdf.append(rdf_values)

            except Exception as e:
                if progress_callback:
                    progress_callback(None, f"块 {idx + 1} 计算警告: {str(e)}")
                continue

        if progress_callback:
            progress_callback(0.95, "正在合并计算结果...")

        if not all_rdf:
            raise RuntimeError("所有块计算均失败")

        avg_rdf = np.mean(all_rdf, axis=0)

        if progress_callback:
            progress_callback(1.0, "RDF 计算完成！")

        return radii, avg_rdf

    def calculate_rdf_matrix(self,
                            elements: Optional[List[str]] = None,
                            r_range: Tuple[float, float] = (0.0, 15.0),
                            nbins: int = 75,
                            chunk_size: int = 100,
                            progress_callback: Optional[Callable] = None) -> dict:
        if self.universe is None or self.dcd_file is None:
            raise ValueError("需要加载轨迹文件才能计算 RDF")

        if elements is None:
            elements = self.get_unique_elements()

        n_pairs = len(elements) * (len(elements) + 1) // 2

        if progress_callback:
            progress_callback(0.0, f"准备计算 {len(elements)} 种元素的 {n_pairs} 个 RDF 对...")

        rdf_matrix = {}
        pair_idx = 0

        for i, elem1 in enumerate(elements):
            for j in range(i, len(elements)):
                elem2 = elements[j]
                pair_name = f"{elem1}-{elem2}"

                try:
                    if progress_callback:
                        progress = (pair_idx / n_pairs) * 0.9
                        progress_callback(progress, f"正在计算 {pair_name} ({pair_idx + 1}/{n_pairs})...")

                    def pair_progress(progress, message):
                        pass

                    selection1 = f"element {elem1}"
                    selection2 = f"element {elem2}"

                    radii, rdf_values = self.calculate_rdf_chunked(
                        selection1,
                        selection2,
                        r_range=r_range,
                        nbins=nbins,
                        chunk_size=chunk_size,
                        progress_callback=pair_progress
                    )

                    rdf_matrix[pair_name] = {
                        'radii': radii,
                        'rdf': rdf_values,
                        'element1': elem1,
                        'element2': elem2
                    }

                except Exception as e:
                    if progress_callback:
                        progress_callback(None, f"{pair_name} 计算失败: {str(e)}")
                    continue

                pair_idx += 1

        if progress_callback:
            progress_callback(1.0, "所有 RDF 对计算完成！")

        return rdf_matrix
