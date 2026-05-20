import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid
import time
import threading
from queue import Queue, Empty


@dataclass
class TaskStatus:
    task_id: str
    status: str  # 'pending', 'running', 'completed', 'failed'
    progress: float = 0.0
    message: str = ''
    result: Any = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None


class AsyncTaskManager:
    def __init__(self, max_workers: int = None):
        self.max_workers = max_workers or max(1, multiprocessing.cpu_count() - 1)
        self.executor = ProcessPoolExecutor(max_workers=self.max_workers)
        self.tasks: Dict[str, TaskStatus] = {}
        self._lock = threading.Lock()
        self._cleanup_thread = threading.Thread(target=self._cleanup_completed, daemon=True)
        self._cleanup_thread.start()

    def _cleanup_completed(self):
        while True:
            time.sleep(60)
            with self._lock:
                current_time = time.time()
                to_remove = [
                    task_id for task_id, task in self.tasks.items()
                    if task.status in ['completed', 'failed']
                    and task.completed_at
                    and current_time - task.completed_at > 3600
                ]
                for task_id in to_remove:
                    del self.tasks[task_id]

    def submit_task(self, func: Callable, *args, **kwargs) -> str:
        task_id = str(uuid.uuid4())
        
        with self._lock:
            self.tasks[task_id] = TaskStatus(
                task_id=task_id,
                status='pending',
                message='任务已排队，等待执行...'
            )
        
        def wrapped_func():
            with self._lock:
                if task_id in self.tasks:
                    self.tasks[task_id].status = 'running'
                    self.tasks[task_id].started_at = time.time()
                    self.tasks[task_id].message = '任务正在执行...'
            
            try:
                result = func(*args, **kwargs)
                
                with self._lock:
                    if task_id in self.tasks:
                        self.tasks[task_id].status = 'completed'
                        self.tasks[task_id].progress = 1.0
                        self.tasks[task_id].result = result
                        self.tasks[task_id].completed_at = time.time()
                        self.tasks[task_id].message = '任务完成！'
                
                return result
            except Exception as e:
                with self._lock:
                    if task_id in self.tasks:
                        self.tasks[task_id].status = 'failed'
                        self.tasks[task_id].error = str(e)
                        self.tasks[task_id].completed_at = time.time()
                        self.tasks[task_id].message = f'任务失败: {str(e)}'
                raise
        
        future = self.executor.submit(wrapped_func)
        self.tasks[task_id]._future = future
        
        return task_id

    def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        with self._lock:
            return self.tasks.get(task_id)

    def update_progress(self, task_id: str, progress: float, message: str = ''):
        with self._lock:
            if task_id in self.tasks:
                self.tasks[task_id].progress = progress
                if message:
                    self.tasks[task_id].message = message

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            task = self.tasks.get(task_id)
            if task and task.status in ['pending', 'running']:
                if hasattr(task, '_future'):
                    task._future.cancel()
                task.status = 'failed'
                task.error = '任务已取消'
                task.completed_at = time.time()
                return True
        return False

    def get_all_tasks(self) -> List[TaskStatus]:
        with self._lock:
            return list(self.tasks.values())

    def shutdown(self):
        self.executor.shutdown(wait=False)


@dataclass
class ProgressCallback:
    task_id: str
    task_manager: AsyncTaskManager

    def __call__(self, progress: float, message: str = ''):
        self.task_manager.update_progress(self.task_id, progress, message)


def compute_msd_chunk(args_tuple):
    pdb_file, dcd_file, selection, msd_type, fft, start, end, step = args_tuple
    
    import MDAnalysis as mda
    from MDAnalysis.analysis import msd
    import numpy as np
    
    try:
        universe = mda.Universe(pdb_file, dcd_file)
        atom_group = universe.select_atoms(selection)
        
        if len(atom_group) == 0:
            return None, None
        
        trajectory_slice = slice(start, end, step)
        
        msd_analysis = msd.EinsteinMSD(
            atom_group, 
            select=selection, 
            msd_type=msd_type, 
            fft=fft
        )
        msd_analysis.run(stop=end, start=start, step=step)
        
        return msd_analysis.lagtimes, msd_analysis.results.timeseries
        
    except Exception as e:
        raise RuntimeError(f"MSD 计算失败: {str(e)}")


def compute_msd_async(
    pdb_file: str,
    dcd_file: str,
    selection: str = 'all',
    msd_type: str = 'xyz',
    fft: bool = True,
    chunk_size: int = 100,
    progress_callback: Optional[Callable] = None
) -> Tuple[np.ndarray, np.ndarray]:
    import MDAnalysis as mda
    import numpy as np
    
    universe = mda.Universe(pdb_file, dcd_file)
    n_frames = len(universe.trajectory)
    
    if progress_callback:
        progress_callback(0.05, "正在分析轨迹文件...")
    
    n_chunks = max(1, n_frames // chunk_size)
    chunk_frame_size = n_frames // n_chunks
    
    chunks = []
    for i in range(n_chunks):
        start = i * chunk_frame_size
        end = min((i + 1) * chunk_frame_size, n_frames)
        if end - start > 10:
            chunks.append((pdb_file, dcd_file, selection, msd_type, fft, start, end, 1))
    
    if progress_callback:
        progress_callback(0.1, f"将任务拆分为 {len(chunks)} 个子任务...")
    
    all_lagtimes = []
    all_msd = []
    
    with ProcessPoolExecutor(max_workers=min(4, len(chunks))) as executor:
        futures = [executor.submit(compute_msd_chunk, chunk) for chunk in chunks]
        
        completed = 0
        for future in as_completed(futures):
            try:
                lagtimes, msd_values = future.result()
                if lagtimes is not None and msd_values is not None:
                    all_lagtimes.append(lagtimes)
                    all_msd.append(msd_values)
            except Exception as e:
                if progress_callback:
                    progress_callback(None, f"子任务失败: {str(e)}")
            
            completed += 1
            if progress_callback:
                progress = 0.1 + 0.85 * (completed / len(futures))
                progress_callback(progress, f"已完成 {completed}/{len(futures)} 个子任务...")
    
    if progress_callback:
        progress_callback(0.95, "正在合并结果...")
    
    if all_msd:
        max_len = max(len(msd) for msd in all_msd)
        padded_msd = []
        for msd in all_msd:
            if len(msd) < max_len:
                padded = np.pad(msd, (0, max_len - len(msd)), mode='edge')
                padded_msd.append(padded)
            else:
                padded_msd.append(msd)
        
        avg_msd = np.mean(padded_msd, axis=0)
        lagtimes = np.arange(len(avg_msd)) * universe.trajectory.dt
        
        if progress_callback:
            progress_callback(1.0, "MSD 计算完成！")
        
        return lagtimes, avg_msd
    else:
        raise RuntimeError("所有子任务均失败")


def compute_msd_by_element_async(
    pdb_file: str,
    dcd_file: str,
    msd_type: str = 'xyz',
    fft: bool = True,
    progress_callback: Optional[Callable] = None
) -> dict:
    import MDAnalysis as mda
    
    universe = mda.Universe(pdb_file, dcd_file)
    elements = list(set(universe.atoms.elements))
    
    if progress_callback:
        progress_callback(0.0, f"检测到 {len(elements)} 种元素...")
    
    results = {}
    
    for i, element in enumerate(elements):
        if progress_callback:
            progress = (i / len(elements)) * 0.9
            progress_callback(progress, f"正在计算元素 {element} 的 MSD...")
        
        try:
            lagtimes, msd_values = compute_msd_async(
                pdb_file, dcd_file,
                selection=f"element {element}",
                msd_type=msd_type,
                fft=fft,
                progress_callback=None
            )
            
            atom_group = universe.select_atoms(f"element {element}")
            results[element] = {
                'lagtimes': lagtimes,
                'msd': msd_values,
                'n_atoms': len(atom_group)
            }
        except Exception as e:
            if progress_callback:
                progress_callback(None, f"元素 {element} 计算失败: {str(e)}")
    
    if progress_callback:
        progress_callback(1.0, "所有元素 MSD 计算完成！")
    
    return results


def load_trajectory_info_async(
    pdb_file: str,
    dcd_file: str,
    progress_callback: Optional[Callable] = None
) -> dict:
    import MDAnalysis as mda
    
    if progress_callback:
        progress_callback(0.0, "正在加载分子系统...")
    
    universe = mda.Universe(pdb_file, dcd_file)
    
    if progress_callback:
        progress_callback(0.3, "正在分析系统信息...")
    
    info = {
        'n_atoms': len(universe.atoms),
        'n_residues': len(universe.residues),
        'n_segments': len(universe.segments),
        'trajectory_length': len(universe.trajectory),
        'timestep': universe.trajectory.dt,
        'total_time': len(universe.trajectory) * universe.trajectory.dt,
        'dimensions': universe.dimensions.tolist() if universe.dimensions is not None else []
    }
    
    if progress_callback:
        progress_callback(0.7, "正在分析原子信息...")
    
    elements = list(set(universe.atoms.elements))
    resnames = list(set(universe.atoms.resnames))
    
    info['elements'] = elements
    info['resnames'] = resnames
    
    if progress_callback:
        progress_callback(1.0, "系统信息加载完成！")
    
    return info


def compute_rdf_async(
    pdb_file: str,
    dcd_file: str,
    selection1: str,
    selection2: str,
    r_min: float = 0.0,
    r_max: float = 15.0,
    nbins: int = 75,
    chunk_size: int = 100,
    progress_callback: Optional[Callable] = None
) -> Tuple[np.ndarray, np.ndarray]:
    import MDAnalysis as mda
    from MDAnalysis.analysis import rdf
    import numpy as np
    
    universe = mda.Universe(pdb_file, dcd_file)
    n_frames = len(universe.trajectory)
    
    if progress_callback:
        progress_callback(0.0, f"开始计算 RDF: {selection1} - {selection2}")
    
    group1 = universe.select_atoms(selection1)
    group2 = universe.select_atoms(selection2)
    
    if len(group1) == 0:
        raise ValueError(f"选择语句 '{selection1}' 没有选中任何原子")
    if len(group2) == 0:
        raise ValueError(f"选择语句 '{selection2}' 没有选中任何原子")
    
    if progress_callback:
        progress_callback(0.05, f"组1原子数: {len(group1)}, 组2原子数: {len(group2)}")
    
    if n_frames < chunk_size * 2:
        if progress_callback:
            progress_callback(0.1, "帧数量较少，直接计算...")
        
        rdf_analysis = rdf.InterRDF(
            group1,
            group2,
            nbins=nbins,
            range=(r_min, r_max),
            verbose=False
        )
        rdf_analysis.run()
        
        if progress_callback:
            progress_callback(1.0, "RDF 计算完成！")
        
        return rdf_analysis.results.bins, rdf_analysis.results.rdf
    
    n_chunks = max(2, n_frames // chunk_size)
    chunk_frame_size = n_frames // n_chunks
    
    if progress_callback:
        progress_callback(0.1, f"将轨迹拆分为 {n_chunks} 个块...")
    
    all_rdf = []
    radii = None
    
    for idx in range(n_chunks):
        start = idx * chunk_frame_size
        end = min((idx + 1) * chunk_frame_size, n_frames)
        
        if end - start < 5:
            continue
        
        try:
            if progress_callback:
                progress = 0.1 + 0.85 * (idx / n_chunks)
                progress_callback(progress, f"正在计算块 {idx + 1}/{n_chunks}...")
            
            rdf_analysis = rdf.InterRDF(
                group1,
                group2,
                nbins=nbins,
                range=(r_min, r_max),
                start=start,
                stop=end,
                step=1,
                verbose=False
            )
            rdf_analysis.run()
            
            if radii is None:
                radii = rdf_analysis.results.bins
            all_rdf.append(rdf_analysis.results.rdf)
            
        except Exception as e:
            if progress_callback:
                progress_callback(None, f"块 {idx + 1} 警告: {str(e)}")
            continue
    
    if progress_callback:
        progress_callback(0.95, "正在合并结果...")
    
    if not all_rdf:
        raise RuntimeError("所有块计算均失败")
    
    avg_rdf = np.mean(all_rdf, axis=0)
    
    if progress_callback:
        progress_callback(1.0, "RDF 计算完成！")
    
    return radii, avg_rdf


def compute_rdf_matrix_async(
    pdb_file: str,
    dcd_file: str,
    elements: list,
    r_min: float = 0.0,
    r_max: float = 15.0,
    nbins: int = 75,
    chunk_size: int = 100,
    progress_callback: Optional[Callable] = None
) -> dict:
    import MDAnalysis as mda
    
    universe = mda.Universe(pdb_file, dcd_file)
    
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
                    progress_callback(progress, f"正在计算 {pair_name}...")
                
                def pair_progress(p, msg):
                    pass
                
                radii, rdf_values = compute_rdf_async(
                    pdb_file,
                    dcd_file,
                    f"element {elem1}",
                    f"element {elem2}",
                    r_min=r_min,
                    r_max=r_max,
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
                    progress_callback(None, f"{pair_name} 失败: {str(e)}")
                continue
            
            pair_idx += 1
    
    if progress_callback:
        progress_callback(1.0, "所有 RDF 对计算完成！")
    
    return rdf_matrix
