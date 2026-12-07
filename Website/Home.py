import streamlit as st
import time
from PIL import Image
from GenZ.Models import MODEL_DICT
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


genz_overview = Image.open('./Website/GenZ Overview.jpg')
llm_parallelization = Image.open('./Website/various parallelism.jpg')
platform_abstraction = Image.open('./Website/GenZ Platform abstraction.jpg')
st.session_state.models = MODEL_DICT.list_models()

st.session_state.systems = ['H100_GPU', 'A100_40GB_GPU', 'A100_80GB_GPU', 'GH200_GPU', 'TPUv4','TPUv5e', 'MI300X', 'Gaudi3', 'Custom']


st.set_page_config(
    page_title="GenZ-LLM Analyzer",
    page_icon="🔬",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/abhibambhaniya/GenZ-LLM-Analyzer/issues',
        'Report a bug': "https://github.com/abhibambhaniya/GenZ-LLM-Analyzer/issues",
        'About': "https://github.com/abhibambhaniya/GenZ-LLM-Analyzer/blob/main/README.md"
    }
)
st.sidebar.info("If this app helps you, consider giving it a star! [⭐️](https://github.com/abhibambhaniya/GenZ-LLM-Analyzer)")
# # Add custom CSS to increase the font size of all text


st.write("# Welcome to GenZ-LLM Analyzer! 👋")

st.page_link("pages/5_Deployment.py", label="推理部署分析 · 并发与 TTFT / TPOT / 吞吐量")

st.image(genz_overview, caption='GenZ Framework Overview', use_container_width=True)

st.write(
    """
    <style>
    div[data-testid="stMarkdownContainer"] p{
    font-size: 20px;
    }
    div[data-testid="stMarkdownContainer"] li{
    font-size: 20px;
    }

    div[data-testid="stMarkdownContainer"] ul{
    font-size: 20px;
    }

    div[data-testid="stImageCaption"]{
    font-size: 20px;
    }

    
    div[data-testid="stExpander"] details summary p{
    font-size: 24px;
    }
    </style>
    

    """,
    unsafe_allow_html=True
)
st.markdown("""GenZ is an analytical tool designed to estimate the platform performance when serving Large Language Model (LLM) workloads.
          
- GenZ can analyze the performance of LLM workloads on different platforms, which are defined as collections of accelerators (like GPUs or TPUs or custom asic) connected by an interconnect network.
- GenZ can simulate distributed LLM inference at the platform scale while exploring various model-level optimizations, a feature not supported by existing frameworks.

GenZ Components: GenZ has three main components:
1. Model Profiler: GenZ determines the exact shape of each operator in the LLM model for different use cases. It also models optimizations like kernel fusion and quantization.
2. NPU Characterizer: This component models the hardware capabilities of an individual accelerator, considering factors like compute FLOPS, memory bandwidth, and efficiency factors for both computation and memory access.
3. Platform Characterizer: This component models the entire inference platform, including multiple NPUs connected via an interconnect network. It considers network properties like link latency, bandwidth, and efficiency, along with parallelism strategies such as data parallel, tensor parallel, and pipeline parallel.
""")



with st.expander("Local installation"):
    st.code("cd Rust_GenZ\ncargo build --release --locked\npython -m pip install '.[website]'\nstreamlit run Website/Home.py", language="bash")
