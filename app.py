import streamlit as st
import tempfile
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
from md_analysis import MDAnalysisBackend
from task_worker import (
    AsyncTaskManager, 
    compute_msd_async, 
    compute_msd_by_element_async, 
    load_trajectory_info_async,
    compute_rdf_async,
    compute_rdf_matrix_async
)

st.set_page_config(
    page_title="分子动力学轨迹分析工具",
    page_icon="🧬",
    layout="wide"
)

if 'task_manager' not in st.session_state:
    st.session_state.task_manager = AsyncTaskManager(max_workers=2)

if 'md_backend' not in st.session_state:
    st.session_state.md_backend = None

if 'msd_results' not in st.session_state:
    st.session_state.msd_results = None

if 'msd_task_id' not in st.session_state:
    st.session_state.msd_task_id = None

if 'rdf_task_id' not in st.session_state:
    st.session_state.rdf_task_id = None

if 'rdf_results' not in st.session_state:
    st.session_state.rdf_results = None

if 'load_task_id' not in st.session_state:
    st.session_state.load_task_id = None

if 'tmp_files' not in st.session_state:
    st.session_state.tmp_files = []

if 'system_info' not in st.session_state:
    st.session_state.system_info = None

def format_file_size(size_bytes: int) -> str:
    if size_bytes == 0:
        return "0 B"
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = int(np.floor(np.log(size_bytes) / np.log(1024)))
    p = np.power(1024, i)
    s = round(size_bytes / p, 2)
    return f"{s} {size_names[i]}"

def cleanup_tmp_files():
    for tmp_file in st.session_state.tmp_files:
        if tmp_file and os.path.exists(tmp_file):
            try:
                os.unlink(tmp_file)
            except:
                pass
    st.session_state.tmp_files = []

st.title("🧬 分子动力学轨迹分析工具")
st.markdown("---")

st.sidebar.header("📁 文件上传")

pdb_file = st.sidebar.file_uploader("上传 PDB 结构文件 (.pdb)", type=['pdb'])
dcd_file = st.sidebar.file_uploader("上传 DCD 轨迹文件 (.dcd)", type=['dcd'])

if pdb_file is not None:
    with st.sidebar:
        with st.spinner("正在处理文件..."):
            cleanup_tmp_files()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdb') as tmp_pdb:
                tmp_pdb.write(pdb_file.getvalue())
                tmp_pdb_path = tmp_pdb.name
                st.session_state.tmp_files.append(tmp_pdb_path)

            tmp_dcd_path = None
            if dcd_file is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.dcd') as tmp_dcd:
                    tmp_dcd.write(dcd_file.getvalue())
                    tmp_dcd_path = tmp_dcd.name
                    st.session_state.tmp_files.append(tmp_dcd_path)
                
                dcd_size = os.path.getsize(tmp_dcd_path)
                size_str = format_file_size(dcd_size)
                
                if dcd_size > 100 * 1024 * 1024:
                    st.warning(f"⚠️ DCD 文件较大 ({size_str})，将使用异步分块处理模式")
                else:
                    st.info(f"📊 DCD 文件大小: {size_str}")

            try:
                use_lazy = dcd_file is not None and os.path.getsize(tmp_dcd_path) > 500 * 1024 * 1024
                
                if use_lazy:
                    st.info("⚡ 大文件检测，启用惰性加载模式")
                    st.session_state.md_backend = MDAnalysisBackend(tmp_pdb_path, tmp_dcd_path, lazy_load=True)
                    
                    def progress_callback(progress, message):
                        pass
                    
                    load_task_id = st.session_state.task_manager.submit_task(
                        load_trajectory_info_async,
                        tmp_pdb_path,
                        tmp_dcd_path,
                        progress_callback
                    )
                    st.session_state.load_task_id = load_task_id
                    st.info("⏳ 正在后台加载系统信息...")
                else:
                    st.session_state.md_backend = MDAnalysisBackend(tmp_pdb_path, tmp_dcd_path)
                    st.session_state.system_info = st.session_state.md_backend.get_system_info()
                    st.success("✅ 文件加载成功！")
                    
            except Exception as e:
                st.error(f"❌ 文件加载失败: {e}")

if st.session_state.load_task_id:
    load_status = st.session_state.task_manager.get_task_status(st.session_state.load_task_id)
    if load_status:
        if load_status.status == 'completed':
            st.session_state.system_info = load_status.result
            st.session_state.load_task_id = None
            st.success("✅ 系统信息加载完成！")
            st.rerun()
        elif load_status.status == 'failed':
            st.error(f"❌ 加载失败: {load_status.error}")
            st.session_state.load_task_id = None
        elif load_status.status == 'running':
            st.info(f"⏳ 正在加载系统信息... {load_status.message}")
            time.sleep(1)
            st.rerun()

if st.session_state.md_backend is not None:
    md_backend = st.session_state.md_backend
    
    if st.session_state.system_info is None and not md_backend.lazy_load:
        st.session_state.system_info = md_backend.get_system_info()
    
    system_info = st.session_state.system_info

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 系统信息", "🎬 3D 可视化", "📈 MSD 分析", "📊 RDF 分析", "🔬 原子信息"])

    with tab1:
        if system_info is not None:
            st.subheader("📊 系统基本信息")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("原子数", system_info['n_atoms'])
            
            with col2:
                st.metric("残基数", system_info['n_residues'])
            
            with col3:
                st.metric("链数", system_info['n_segments'])
            
            with col4:
                st.metric("轨迹帧数", system_info['trajectory_length'])
            
            if system_info.get('timestep', 0) > 0:
                col5, col6 = st.columns(2)
                
                with col5:
                    st.metric("时间步长 (ps)", f"{system_info['timestep']:.2f}")
                
                with col6:
                    st.metric("总模拟时间 (ps)", f"{system_info['total_time']:.2f}")
            
            if system_info.get('dimensions'):
                st.subheader("📐 模拟盒子尺寸")
                dims = system_info['dimensions']
                dim_df = pd.DataFrame({
                    '参数': ['a (Å)', 'b (Å)', 'c (Å)', 'α (°)', 'β (°)', 'γ (°)'],
                    '值': dims
                })
                st.dataframe(dim_df, use_container_width=True)
            
            if 'elements' in system_info:
                st.subheader("🔬 系统元素组成")
                element_df = pd.DataFrame({
                    '元素': system_info['elements']
                })
                st.dataframe(element_df, use_container_width=True)
        else:
            st.info("⏳ 系统信息正在加载中...")

    with tab2:
        if system_info is not None:
            st.subheader("🎬 3D 分子可视化")
            
            vis_col1, vis_col2 = st.columns([3, 1])
            
            with vis_col2:
                st.subheader("⚙️ 显示设置")
                
                representation = st.selectbox(
                    "显示模式",
                    ["line", "cross", "stick", "ball+stick", "cartoon", "sphere", "surface"],
                    index=3
                )
                
                color_scheme = st.selectbox(
                    "配色方案",
                    ["chain", "residue", "secondary structure", "element", "resname"],
                    index=3
                )
                
                if system_info['trajectory_length'] > 1:
                    frame_index = st.slider(
                        "选择帧",
                        min_value=0,
                        max_value=system_info['trajectory_length'] - 1,
                        value=0,
                        step=1
                    )
                    
                    play_animation = st.checkbox("播放动画", value=False)
                    
                    if play_animation:
                        animation_speed = st.slider(
                            "动画速度 (fps)",
                            min_value=1,
                            max_value=50,
                            value=10
                        )
                else:
                    frame_index = 0
                    play_animation = False
            
            with vis_col1:
                try:
                    import py3Dmol

                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdb') as tmp_frame:
                        md_backend.export_to_pdb(tmp_frame.name, frame_index)
                        
                        with open(tmp_frame.name, 'r') as f:
                            pdb_content = f.read()
                        
                        view = py3Dmol.view(width=800, height=600)
                        view.addModel(pdb_content, 'pdb')
                        view.setStyle({representation: {'colorscheme': color_scheme}})
                        view.zoomTo()
                        
                        if play_animation and system_info['trajectory_length'] > 1:
                            st.info(f"⏱️ 当前帧: {frame_index + 1}/{system_info['trajectory_length']}")
                        
                        html = view._make_html()
                        st.components.v1.html(html, width=800, height=600)
                        
                    st.success(f"✅ 3D 结构已加载")
                    
                except ImportError:
                    st.warning("⚠️ py3Dmol 未安装，请运行: pip install py3Dmol")
                    st.info("正在使用备用可视化方式...")
                    
                    positions = md_backend.get_trajectory_frame(frame_index)
                    atoms_df = md_backend.get_atom_info()
                    
                    fig_3d = go.Figure(data=[go.Scatter3d(
                        x=positions[:, 0],
                        y=positions[:, 1],
                        z=positions[:, 2],
                        mode='markers',
                        marker=dict(
                            size=4,
                            color=atoms_df['element'].astype('category').cat.codes,
                            colorscale='Viridis',
                            opacity=0.8
                        ),
                        text=atoms_df['name'],
                        hovertemplate='<b>%{text}</b><br>Position: (%{x:.2f}, %{y:.2f}, %{z:.2f})',
                        name=''
                    )])
                    
                    fig_3d.update_layout(
                        scene=dict(
                            xaxis_title='X (Å)',
                            yaxis_title='Y (Å)',
                            zaxis_title='Z (Å)',
                        ),
                        margin=dict(l=0, r=0, b=0, t=0),
                        height=600
                    )
                    
                    st.plotly_chart(fig_3d, use_container_width=True)
        else:
            st.info("⏳ 请等待系统信息加载完成...")

    with tab3:
        st.subheader("📈 均方位移 (MSD) 分析")
        
        if system_info is not None and system_info['trajectory_length'] > 1:
            msd_col1, msd_col2 = st.columns([1, 3])
            
            with msd_col1:
                st.subheader("⚙️ MSD 计算设置")
                
                is_large_file = md_backend.is_large_file(100) if hasattr(md_backend, 'is_large_file') else False
                
                if is_large_file:
                    st.info("🚀 大文件模式：将使用分块异步计算")
                
                selection_options = md_backend.get_selection_options()
                default_selection = st.selectbox(
                    "原子选择",
                    selection_options,
                    index=0
                )
                
                custom_selection = st.text_input(
                    "自定义选择 (可选)",
                    value=""
                )
                
                msd_type = st.selectbox(
                    "MSD 类型",
                    ['xyz', 'x', 'y', 'z'],
                    index=0
                )
                
                use_fft = st.checkbox("使用 FFT 加速", value=True)
                
                by_element = st.checkbox("按元素分组计算", value=False)
                
                chunk_size = st.slider(
                    "分块大小（帧）",
                    min_value=50,
                    max_value=500,
                    value=100,
                    step=50,
                    help="大文件建议使用较小的分块大小"
                )
                
                col_calc, col_cancel = st.columns(2)
                
                with col_calc:
                    calculate_btn = st.button("🔬 计算 MSD", type="primary", disabled=st.session_state.msd_task_id is not None)
                
                with col_cancel:
                    if st.session_state.msd_task_id:
                        cancel_btn = st.button("❌ 取消计算", type="secondary")
                        if cancel_btn:
                            st.session_state.task_manager.cancel_task(st.session_state.msd_task_id)
                            st.session_state.msd_task_id = None
                            st.rerun()
                
                if calculate_btn:
                    selection = custom_selection if custom_selection else default_selection
                    
                    if is_large_file:
                        st.info(f"🚀 正在提交异步计算任务...")
                        
                        progress_placeholder = st.empty()
                        status_placeholder = st.empty()
                        
                        def msd_progress_callback(progress, message):
                            if progress is not None:
                                progress_placeholder.progress(progress)
                            if message:
                                status_placeholder.info(f"⏳ {message}")
                        
                        try:
                            if by_element:
                                task_id = st.session_state.task_manager.submit_task(
                                    compute_msd_by_element_async,
                                    md_backend.pdb_file,
                                    md_backend.dcd_file,
                                    msd_type,
                                    use_fft,
                                    msd_progress_callback
                                )
                            else:
                                task_id = st.session_state.task_manager.submit_task(
                                    compute_msd_async,
                                    md_backend.pdb_file,
                                    md_backend.dcd_file,
                                    selection,
                                    msd_type,
                                    use_fft,
                                    chunk_size,
                                    msd_progress_callback
                                )
                            
                            st.session_state.msd_task_id = task_id
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"❌ 任务提交失败: {e}")
                    else:
                        with st.status("正在计算 MSD...", expanded=True) as status:
                            try:
                                selection = custom_selection if custom_selection else default_selection
                                
                                progress_bar = st.progress(0)
                                status_text = st.empty()
                                
                                def progress_callback(progress, message):
                                    if progress is not None:
                                        progress_bar.progress(min(progress, 1.0))
                                    if message:
                                        status_text.info(message)
                                
                                if by_element:
                                    msd_results = md_backend.calculate_msd_by_element_chunked(
                                        msd_type=msd_type,
                                        fft=use_fft,
                                        chunk_size=chunk_size,
                                        progress_callback=progress_callback
                                    )
                                    st.session_state.msd_results = msd_results
                                else:
                                    lagtimes, msd_values = md_backend.calculate_msd_chunked(
                                        selection=selection,
                                        msd_type=msd_type,
                                        fft=use_fft,
                                        chunk_size=chunk_size,
                                        progress_callback=progress_callback
                                    )
                                    st.session_state.msd_results = {
                                        'single': {
                                            'lagtimes': lagtimes,
                                            'msd': msd_values,
                                            'selection': selection
                                        }
                                    }
                                
                                status.update(label="✅ MSD 计算完成！", state="complete", expanded=False)
                                
                            except Exception as e:
                                status.update(label=f"❌ MSD 计算失败: {e}", state="error", expanded=True)
            
            with msd_col2:
                if st.session_state.msd_task_id:
                    task_status = st.session_state.task_manager.get_task_status(st.session_state.msd_task_id)
                    
                    if task_status:
                        if task_status.status == 'running':
                            st.info(f"⏳ 计算进行中: {task_status.message}")
                            progress = int(task_status.progress * 100)
                            st.progress(progress)
                            time.sleep(1)
                            st.rerun()
                        
                        elif task_status.status == 'completed':
                            result = task_status.result
                            
                            if isinstance(result, tuple) and len(result) == 2:
                                lagtimes, msd_values = result
                                st.session_state.msd_results = {
                                    'single': {
                                        'lagtimes': lagtimes,
                                        'msd': msd_values,
                                        'selection': '自定义选择'
                                    }
                                }
                            else:
                                st.session_state.msd_results = result
                            
                            st.session_state.msd_task_id = None
                            st.success("✅ MSD 计算完成！")
                            st.rerun()
                        
                        elif task_status.status == 'failed':
                            st.error(f"❌ 计算失败: {task_status.error}")
                            st.session_state.msd_task_id = None
                
                if st.session_state.msd_results is not None and st.session_state.msd_task_id is None:
                    msd_results = st.session_state.msd_results
                    
                    fig = go.Figure()
                    
                    if 'single' in msd_results:
                        result = msd_results['single']
                        lagtimes = result['lagtimes']
                        msd_values = result['msd']
                        
                        fig.add_trace(go.Scatter(
                            x=lagtimes,
                            y=msd_values,
                            mode='lines+markers',
                            name=f"{result['selection']}",
                            line=dict(width=2),
                            marker=dict(size=4)
                        ))
                        
                        if len(lagtimes) > 1:
                            slope, intercept = np.polyfit(lagtimes, msd_values, 1)
                            r2 = np.corrcoef(lagtimes, msd_values)[0, 1]**2
                            
                            st.markdown(f"**线性拟合结果:**")
                            st.markdown(f"- 扩散系数 D = {slope/6:.4f} Å²/ps")
                            st.markdown(f"- R² = {r2:.4f}")
                    
                    else:
                        colors = px.colors.qualitative.Plotly
                        for i, (element, result) in enumerate(msd_results.items()):
                            fig.add_trace(go.Scatter(
                                x=result['lagtimes'],
                                y=result['msd'],
                                mode='lines+markers',
                                name=f"{element} (N={result['n_atoms']})"
                            ))
                    
                    fig.update_layout(
                        title="均方位移 (MSD) vs 滞后时间",
                        xaxis_title="滞后时间 (ps)",
                        yaxis_title="MSD (Å²)",
                        height=500,
                        legend=dict(
                            yanchor="top",
                            y=0.99,
                            xanchor="left",
                            x=0.01
                        )
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if 'single' in msd_results:
                        msd_df = pd.DataFrame({
                            '滞后时间 (ps)': msd_results['single']['lagtimes'],
                            'MSD (Å²)': msd_results['single']['msd']
                        })
                        st.subheader("📋 MSD 数据表格")
                        st.dataframe(msd_df, use_container_width=True)
                        
                        csv = msd_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 下载 MSD 数据",
                            data=csv,
                            file_name='msd_results.csv',
                            mime='text/csv'
                        )
                elif st.session_state.msd_task_id is None:
                    st.info("👈 请在左侧设置参数并点击计算 MSD")
        elif system_info is None:
            st.info("⏳ 请等待系统信息加载完成...")
        else:
            st.info("⚠️ 需要加载 DCD 轨迹文件才能进行 MSD 分析")

    with tab4:
        st.subheader("📊 径向分布函数 (RDF) 分析")
        
        if system_info is not None and system_info['trajectory_length'] > 1:
            rdf_col1, rdf_col2 = st.columns([1, 3])
            
            with rdf_col1:
                st.subheader("⚙️ RDF 计算设置")
                
                is_large_file = md_backend.is_large_file(100) if hasattr(md_backend, 'is_large_file') else False
                
                if is_large_file:
                    st.info("🚀 大文件模式：将使用分块异步计算")
                
                elements = md_backend.get_unique_elements() if hasattr(md_backend, 'get_unique_elements') else []
                resnames = md_backend.get_unique_resnames() if hasattr(md_backend, 'get_unique_resnames') else []
                
                calc_mode = st.radio(
                    "计算模式",
                    ["单对计算", "元素矩阵"],
                    index=0,
                    help="单对计算：选择两种原子类型计算RDF；元素矩阵：计算所有元素对的RDF"
                )
                
                if calc_mode == "单对计算":
                    selection_mode = st.radio(
                        "选择方式",
                        ["按元素", "按残基名", "自定义选择"],
                        index=0
                    )
                    
                    if selection_mode == "按元素":
                        if len(elements):
                            elem1 = st.selectbox("原子类型 1", elements, index=0, key='rdf_elem1')
                            elem2 = st.selectbox("原子类型 2", elements, index=min(1, len(elements)-1), key='rdf_elem2')
                            selection1 = f"element {elem1}"
                            selection2 = f"element {elem2}"
                        else:
                            st.warning("未检测到元素信息")
                            selection1 = "all"
                            selection2 = "all"
                            
                    elif selection_mode == "按残基名":
                        if len(resnames):
                            res1 = st.selectbox("残基名 1", resnames, index=0, key='rdf_res1')
                            res2 = st.selectbox("残基名 2", resnames, index=min(1, len(resnames)-1), key='rdf_res2')
                            selection1 = f"resname {res1}"
                            selection2 = f"resname {res2}"
                        else:
                            st.warning("未检测到残基名信息")
                            selection1 = "all"
                            selection2 = "all"
                    else:
                        selection1 = st.text_input("自定义选择 1", value="all", key='rdf_sel1')
                        selection2 = st.text_input("自定义选择 2", value="all", key='rdf_sel2')
                
                else:
                    if len(elements):
                        selected_elements = st.multiselect(
                            "选择元素",
                            elements,
                            default=elements
                        )
                    else:
                        selected_elements = []
                        st.warning("未检测到元素信息")
                
                col_r_min, col_r_max = st.columns(2)
                with col_r_min:
                    r_min = st.number_input("最小半径 (Å)", value=0.0, min_value=0.0, step=0.5, key='rdf_rmin')
                with col_r_max:
                    r_max = st.number_input("最大半径 (Å)", value=15.0, min_value=1.0, step=1.0, key='rdf_rmax')
                
                nbins = st.slider("箱数", min_value=30, max_value=200, value=75, step=5, key='rdf_nbins')
                
                chunk_size = st.slider("分块大小（帧）", min_value=50, max_value=500, value=100, step=50, help="大文件建议使用较小的分块大小", key='rdf_chunk')
                
                col_calc, col_cancel_rdf = st.columns(2)
                
                with col_calc:
                    calculate_rdf_btn = st.button("🔬 计算 RDF", type="primary", disabled=st.session_state.rdf_task_id is not None, key='calc_rdf')
                
                with col_cancel_rdf:
                    if st.session_state.rdf_task_id:
                        cancel_rdf_btn = st.button("❌ 取消计算", type="secondary", key='cancel_rdf')
                        if cancel_rdf_btn:
                            st.session_state.task_manager.cancel_task(st.session_state.rdf_task_id)
                            st.session_state.rdf_task_id = None
                            st.rerun()
                
                if calculate_rdf_btn:
                    if calc_mode == "单对计算":
                        if is_large_file:
                            st.info("🚀 正在提交异步计算任务...")
                            
                            def rdf_progress_callback(progress, message):
                                pass
                            
                            try:
                                task_id = st.session_state.task_manager.submit_task(
                                    compute_rdf_async,
                                    md_backend.pdb_file,
                                    md_backend.dcd_file,
                                    selection1,
                                    selection2,
                                    r_min,
                                    r_max,
                                    nbins,
                                    chunk_size,
                                    rdf_progress_callback
                                )
                                
                                st.session_state.rdf_task_id = task_id
                                st.rerun()
                                
                            except Exception as e:
                                st.error(f"❌ 任务提交失败: {e}")
                        else:
                            with st.status("正在计算 RDF...", expanded=True) as status:
                                try:
                                    progress_bar = st.progress(0)
                                    status_text = st.empty()
                                    
                                    def progress_callback(progress, message):
                                        if progress is not None:
                                            progress_bar.progress(min(progress, 1.0))
                                        if message:
                                            status_text.info(message)
                                    
                                    radii, rdf_values = md_backend.calculate_rdf_chunked(
                                        selection1=selection1,
                                        selection2=selection2,
                                        r_range=(r_min, r_max),
                                        nbins=nbins,
                                        chunk_size=chunk_size,
                                        progress_callback=progress_callback
                                    )
                                    
                                    st.session_state.rdf_results = {
                                        'single': {
                                            'radii': radii,
                                            'rdf': rdf_values,
                                            'selection1': selection1,
                                            'selection2': selection2
                                        }
                                    }
                                    
                                    status.update(label="✅ RDF 计算完成！", state="complete", expanded=False)
                                    
                                except Exception as e:
                                    status.update(label=f"❌ RDF 计算失败: {e}", state="error", expanded=True)
                    else:
                        if len(selected_elements) >= 2:
                            if is_large_file:
                                st.info("🚀 正在提交异步计算任务...")
                                
                                def rdf_matrix_progress(progress, message):
                                    pass
                                
                                try:
                                    task_id = st.session_state.task_manager.submit_task(
                                        compute_rdf_matrix_async,
                                        md_backend.pdb_file,
                                        md_backend.dcd_file,
                                        selected_elements,
                                        r_min,
                                        r_max,
                                        nbins,
                                        chunk_size,
                                        rdf_matrix_progress
                                    )
                                    
                                    st.session_state.rdf_task_id = task_id
                                    st.rerun()
                                    
                                except Exception as e:
                                    st.error(f"❌ 任务提交失败: {e}")
                            else:
                                with st.status("正在计算 RDF 矩阵...", expanded=True) as status:
                                    try:
                                        progress_bar = st.progress(0)
                                        status_text = st.empty()
                                        
                                        def progress_callback(progress, message):
                                            if progress is not None:
                                                progress_bar.progress(min(progress, 1.0))
                                            if message:
                                                status_text.info(message)
                                        
                                        rdf_matrix = md_backend.calculate_rdf_matrix(
                                            elements=selected_elements,
                                            r_range=(r_min, r_max),
                                            nbins=nbins,
                                            chunk_size=chunk_size,
                                            progress_callback=progress_callback
                                        )
                                        
                                        st.session_state.rdf_results = rdf_matrix
                                        
                                        status.update(label="✅ RDF 矩阵计算完成！", state="complete", expanded=False)
                                        
                                    except Exception as e:
                                        status.update(label=f"❌ RDF 计算失败: {e}", state="error", expanded=True)
                        else:
                            st.warning("请至少选择 2 种以上元素")
            
            with rdf_col2:
                if st.session_state.rdf_task_id:
                    task_status = st.session_state.task_manager.get_task_status(st.session_state.rdf_task_id)
                    
                    if task_status:
                        if task_status.status == 'running':
                            st.info(f"⏳ 计算进行中: {task_status.message}")
                            progress = int(task_status.progress * 100)
                            st.progress(progress)
                            time.sleep(1)
                            st.rerun()
                        
                        elif task_status.status == 'completed':
                            result = task_status.result
                            
                            if isinstance(result, tuple) and len(result) == 2:
                                radii, rdf_values = result
                                st.session_state.rdf_results = {
                                    'single': {
                                        'radii': radii,
                                        'rdf': rdf_values,
                                        'selection1': '自定义选择',
                                        'selection2': '自定义选择'
                                    }
                                }
                            else:
                                st.session_state.rdf_results = result
                            
                            st.session_state.rdf_task_id = None
                            st.success("✅ RDF 计算完成！")
                            st.rerun()
                        
                        elif task_status.status == 'failed':
                            st.error(f"❌ 计算失败: {task_status.error}")
                            st.session_state.rdf_task_id = None
                
                if st.session_state.rdf_results is not None and st.session_state.rdf_task_id is None:
                    rdf_results = st.session_state.rdf_results
                    
                    if 'single' in rdf_results:
                        result = rdf_results['single']
                        radii = result['radii']
                        rdf_values = result['rdf']
                        
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=radii,
                            y=rdf_values,
                            mode='lines',
                            name=f"{result['selection1']} - {result['selection2']}",
                            line=dict(width=2)
                        ))
                        
                        fig.update_layout(
                            title=f"径向分布函数: {result['selection1']} - {result['selection2']}",
                            xaxis_title="半径 r (Å)",
                            yaxis_title="g(r)",
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        rdf_df = pd.DataFrame({
                            '半径 (Å)': radii,
                            'g(r)': rdf_values
                        })
                        st.subheader("📋 RDF 数据表格")
                        st.dataframe(rdf_df, use_container_width=True)
                        
                        csv = rdf_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 下载 RDF 数据",
                            data=csv,
                            file_name='rdf_results.csv',
                            mime='text/csv',
                            key='download_rdf_single'
                        )
                    else:
                        fig = go.Figure()
                        for pair_name, result in rdf_results.items():
                            fig.add_trace(go.Scatter(
                                x=result['radii'],
                                y=result['rdf'],
                                mode='lines',
                                name=pair_name,
                                line=dict(width=2)
                            ))
                        
                        fig.update_layout(
                            title="径向分布函数 (RDF)",
                            xaxis_title="半径 r (Å)",
                            yaxis_title="g(r)",
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        all_data = {}
                        for pair_name, result in rdf_results.items():
                            all_data['半径 (Å)'] = result['radii']
                            all_data[f"g(r) - {pair_name}"] = result['rdf']
                        
                        rdf_df = pd.DataFrame(all_data)
                        st.subheader("📋 RDF 数据表格")
                        st.dataframe(rdf_df, use_container_width=True)
                        
                        csv = rdf_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 下载 RDF 数据",
                            data=csv,
                            file_name='rdf_matrix_results.csv',
                            mime='text/csv',
                            key='download_rdf_matrix'
                        )
                        
                elif st.session_state.rdf_task_id is None:
                    st.info("👈 请在左侧设置参数并点击计算 RDF")
        elif system_info is None:
            st.info("⏳ 请等待系统信息加载完成...")
        else:
            st.info("⚠️ 需要加载 DCD 轨迹文件才能进行 RDF 分析")

    with tab5:
        if system_info is not None:
            st.subheader("🔬 原子信息")
            atoms_df = md_backend.get_atom_info()
            st.dataframe(atoms_df, use_container_width=True)
            
            csv = atoms_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 下载原子信息",
                data=csv,
                file_name='atom_info.csv',
                mime='text/csv'
            )
        else:
            st.info("⏳ 请等待系统信息加载完成...")

else:
    st.info("👈 请在左侧上传 PDB 结构文件和 DCD 轨迹文件")
    
    st.markdown("### 使用说明")
    st.markdown("""
    1. **上传文件**:
    - 上传 PDB 结构文件和 DCD 轨迹文件
    
    2. **功能模块**:
    - **系统信息**: 查看分子系统的基本信息
    - **3D 可视化**: 使用 py3Dmol 查看分子结构和轨迹动画
    - **MSD 分析**: 计算并绘制均方位移曲线（支持大文件异步处理）
    - **原子信息**: 查看所有原子的详细信息
    
    3. **大文件处理**:
    - 大于 100MB 的 DCD 文件将自动启用分块处理
    - 大于 500MB 的 DCD 文件将启用惰性加载
    - 计算任务在后台异步执行，不会阻塞页面
    """)
    
    st.markdown("### 支持的文件格式")
    st.markdown("""
    - **PDB**: Protein Data Bank 格式
    - **DCD**: CHARMM/LAMMPS 轨迹格式
    """)
