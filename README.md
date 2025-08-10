# HackNation-Mini-AlphaFold-Small-Scale-Protein-Structure-Drug-Discovery-AI

# Overview

Mini AlphaFold is a lightweight AI system for protein structure analysis that provides accessible computational biology tools without requiring massive computational resources. The system now incorporates industry-standard datasets (PDB, CB513, BindingDB, ChEMBL, SCOPe), pre-trained protein language models (ESM-2, ProtBERT), advanced molecular visualization tools, and experimental diffusion models for protein design. The application focuses on democratizing protein research through an intuitive Streamlit interface while maintaining computational efficiency with models ≤50M parameters.


# System Architecture

## Frontend Architecture
- **Streamlit Web Application**: Single-page application (`app.py`) providing an interactive interface for protein analysis
- **Component-based UI**: Modular interface with sidebar controls and main content area
- **Session State Management**: Maintains user data and model loading state across interactions
- **Real-time Visualization**: Plotly-based interactive charts and graphs for protein structure visualization

## Backend Architecture
- **Model-based Architecture**: Three specialized AI models for different protein analysis tasks:
  - `SecondaryStructurePredictor`: CNN-RNN hybrid for predicting protein folding patterns (helix, sheet, coil)
  - `ProteinClassifier`: Classification system for protein family identification
  - `BindingAffinityEstimator`: Graph neural network for protein-ligand binding prediction
- **PyTorch Framework**: All models built using PyTorch with automatic GPU/CPU detection
- **Caching Strategy**: Streamlit's `@st.cache_resource` decorator for model persistence across sessions

## Data Processing Pipeline
- **Sequence Validation**: Comprehensive protein sequence validation with length limits and amino acid verification
- **Feature Engineering**: Conversion of protein sequences to numerical representations for model input
- **Synthetic Data Generation**: CB513-like dataset generation for training and demonstration
- **BioPython Integration**: Leverages BioPython for protein property calculations and sequence analysis

## Visualization System
- **Interactive Plotting**: Plotly-based visualization system for secondary structure representation
- **Color-coded Structures**: Distinct color schemes for different protein structural elements
- **Real-time Updates**: Dynamic chart generation based on prediction results
- **Export Capabilities**: Visualization results can be saved and shared

## Model Architecture Decisions
- **Lightweight Design**: Models constrained to ≤50M parameters for fast inference
- **Hybrid Architectures**: Combines CNNs for local pattern recognition with RNNs for sequence modeling
- **Multi-head Attention**: Used in binding affinity estimation for protein-ligand interactions
- **Transfer Learning Ready**: Architecture designed to accommodate pre-trained protein embeddings (ESM-2, ProtBERT)

## Dataset Integration Architecture
- **Modular Dataset Loaders**: Factory pattern for consistent access to protein databases
- **API Integration**: REST API clients for PDB, ChEMBL with automatic caching
- **Synthetic Data Generation**: Realistic data generation for CB513, BindingDB, SCOPe when real data unavailable
- **Cache Management**: Local file system caching for processed datasets and API responses

## Pre-trained Model Integration
- **Embedding Pipeline**: Unified interface for ESM-2 and ProtBERT-style embeddings
- **Tokenization**: Specialized tokenizers for protein sequences with amino acid vocabularies
- **Transfer Learning**: Feature extraction from pre-trained representations for downstream tasks
- **Memory Optimization**: Model compression and quantization for deployment efficiency

## Advanced Visualization System
- **3D Structure Generation**: Pseudo-3D coordinate generation based on secondary structure predictions
- **Interactive Plotting**: Multi-layered Plotly visualizations with hover information and custom coloring
- **Web Integration**: Mol* viewer embedding for authentic PDB structure visualization
- **Export Capabilities**: PyMOL script generation for professional molecular graphics

## Experimental Diffusion Architecture
- **Denoising Networks**: Transformer-based architectures for protein sequence and structure generation
- **Diffusion Schedulers**: Linear beta scheduling for controlled noise addition and removal
- **Message Passing**: Graph neural networks for protein-ligand interaction modeling
- **Sampling Strategies**: Probabilistic sampling with temperature control for diversity

# External Dependencies

## Core ML Framework
- **PyTorch**: Primary deep learning framework for model implementation and training
- **NumPy**: Numerical computing for array operations and mathematical functions
- **Scikit-learn**: Machine learning utilities for PCA, data preprocessing, and model evaluation

## Biological Data Processing
- **BioPython**: Protein sequence analysis, property calculations, and biological data handling
- **Sequence Analysis**: ProteinAnalysis module for molecular weight, isoelectric point calculations

## Web Application Framework
- **Streamlit**: Complete web application framework providing UI components and session management
- **Interactive Components**: File uploaders, selectboxes, sliders, and real-time feedback

## Data Visualization
- **Plotly**: Interactive plotting library for protein structure visualization
- **Plotly Express**: High-level plotting interface for rapid chart generation
- **Plotly Graph Objects**: Low-level plotting control for custom visualizations

## Data Management
- **Pandas**: Data manipulation and analysis for structured protein datasets
- **Local File System**: Caching mechanism for processed datasets and model states
- **Requests**: HTTP library for API calls to external protein databases

## Development Dependencies
- **Python Standard Library**: Regular expressions, datetime, os modules for basic functionality
- **Type Hints**: Typing module for code documentation and IDE support

## Dataset Integration
- **PDB (Protein Data Bank)**: Access to experimentally determined 3D protein structures via REST API
- **CB513 Dataset**: Secondary structure benchmark dataset (synthetic generation for demo)
- **BindingDB**: Protein-ligand binding affinity data (synthetic generation for demo)
- **ChEMBL**: Bioactive molecules and drug discovery data via REST API
- **SCOPe**: Structural classification of proteins (synthetic generation for demo)

## Pre-trained Model Integration
- **ESM-2 Style Embeddings**: Meta AI's protein language model architecture (simplified 6-layer implementation)
- **ProtBERT Style Embeddings**: BERT-based protein embeddings (simplified 4-layer implementation)
- **Transfer Learning Pipeline**: Infrastructure for leveraging pre-trained representations

## Advanced Visualization Tools
- **3D Structure Visualization**: Pseudo-3D protein structure generation and interactive plotting
- **Mol* Viewer Integration**: Web-based molecular visualization through embedded HTML components
- **PyMOL Script Generation**: Automated script creation for professional molecular visualization
- **Binding Site Analysis**: Interactive visualization of protein-ligand interaction predictions

## Experimental Diffusion Models
- **ProteinMPNN Style**: Sequence design given structural constraints using message passing networks
- **DiffDock Style**: Protein-ligand docking prediction using diffusion-based pose generation
- **Molecular Generation Pipeline**: End-to-end framework for AI-driven protein and ligand design


## Features

- **Protein Sequence Analysis**: Comprehensive validation and property calculations
- **Secondary Structure Prediction**: CNN-RNN hybrid model for helix/sheet/coil prediction
- **Protein Classification**: ESM-2 style model for protein family identification
- **Binding Affinity Estimation**: Graph neural network for protein-ligand interactions
- **Pre-trained Embeddings**: ESM-2 and ProtBERT implementations
- **3D Visualization**: Interactive molecular structures with Mol* viewer integration
- **Dataset Integration**: PDB, CB513, BindingDB, ChEMBL, SCOPe databases
- **Diffusion Models**: Experimental protein design and molecular docking

## System Requirements

- **Python**: 3.8 or higher
- **RAM**: Minimum 4GB (8GB recommended)
- **Storage**: 2GB free space for models and cache
- **Network**: Internet connection for dataset APIs (optional)

## Installation

### Method 1: Using UV (Recommended)

```bash
# Clone or download the project
git clone <repository-url>
cd mini-alphafold

# Install UV if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv add streamlit torch plotly biopython numpy pandas scikit-learn reportlab requests
```

### Method 2: Using pip

```bash
# Clone or download the project
git clone <repository-url>
cd mini-alphafold

# Create virtual environment (recommended)
python -m venv mini_alphafold_env
source mini_alphafold_env/bin/activate  # On Windows: mini_alphafold_env\Scripts\activate

# Install dependencies
pip install streamlit torch plotly biopython numpy pandas scikit-learn reportlab requests
```

### Method 3: Using conda

```bash
# Create conda environment
conda create -n mini_alphafold python=3.9
conda activate mini_alphafold

# Install dependencies
conda install streamlit pytorch plotly numpy pandas scikit-learn requests
pip install biopython reportlab  # These may not be available via conda
```

## Quick Start

### 1. Basic Setup

```bash
# Navigate to project directory
cd mini-alphafold

# Create Streamlit configuration (if not exists)
mkdir -p .streamlit
```

### 2. Run the Application

```bash
# Start the web application
streamlit run app.py --server.port 5000
```

The application will be available at `http://localhost:5000`

### 3. Using with Replit

If running on Replit, the workflow is automatically configured. Simply:
1. Fork or import the project to Replit
2. Dependencies will be installed automatically
3. The app will start on port 5000

## Configuration

### Streamlit Configuration

The project includes a `.streamlit/config.toml` file with optimized settings:

```toml
[server]
headless = true
address = "0.0.0.0"
port = 5000

[theme]
base = "light"
```

### Model Configuration

Models are automatically downloaded and cached on first use. Cache location:
- Linux/Mac: `~/.cache/mini_alphafold/`
- Windows: `%APPDATA%\mini_alphafold\cache\`

## Usage Guide

### 1. Protein Sequence Analysis
- Enter a protein sequence in single-letter amino acid format
- View calculated properties (molecular weight, isoelectric point, etc.)
- Analyze sequence composition and characteristics

### 2. Secondary Structure Prediction
- Input protein sequence
- Get predictions for alpha-helix, beta-sheet, and coil regions
- View interactive visualization of structural elements

### 3. Advanced Modeling
- Generate protein embeddings using ESM-2 or ProtBERT models
- Explore dataset examples from PDB, CB513, and other databases
- Experiment with diffusion models for protein design

### 4. Molecular Visualization
- Generate 3D protein structures from predictions
- Create PyMOL scripts for professional visualization
- Analyze binding sites and molecular interactions

## Datasets

The system supports multiple protein databases:

| Dataset | Description | Access |
|---------|-------------|--------|
| PDB | Protein Data Bank structures | API integration |
| CB513 | Secondary structure benchmark | Synthetic generation |
| BindingDB | Protein-ligand binding data | Synthetic generation |
| ChEMBL | Bioactive molecules | API integration |
| SCOPe | Structural classification | Synthetic generation |

## Model Architecture

### Core Models
- **Secondary Structure Predictor**: 15M parameters, CNN-RNN hybrid
- **Protein Classifier**: 25M parameters, ESM-2 style architecture
- **Binding Affinity Estimator**: 8M parameters, graph neural network

### Pre-trained Embeddings
- **ESM-2 Style**: 768-dimensional protein embeddings
- **ProtBERT Style**: 512-dimensional BERT-based embeddings

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Ensure all dependencies are installed
   pip install --upgrade streamlit torch biopython
   ```

2. **Memory Issues**
   - Reduce batch size in model configuration
   - Close other applications to free RAM
   - Use CPU-only mode if GPU memory is limited

3. **Network Connectivity**
   - PDB and ChEMBL APIs require internet connection
   - Fallback to synthetic data if APIs are unavailable
   - Check firewall settings if requests timeout

4. **Port Already in Use**
   ```bash
   # Use different port
   streamlit run app.py --server.port 8501
   ```

### Performance Optimization

- **CPU Usage**: Models automatically detect and use available CPU cores
- **GPU Support**: CUDA-compatible GPUs are automatically utilized if available
- **Caching**: Results are cached to improve repeated query performance

## Development

### Project Structure

```
mini-alphafold/
├── app.py                      # Main Streamlit application
├── data/
│   └── dataset_loaders.py      # Dataset integration
├── models/
│   ├── protein_models.py       # Core ML models
│   ├── pretrained_embeddings.py # ESM-2/ProtBERT implementations
│   └── diffusion_models.py     # Experimental diffusion architectures
├── utils/
│   └── molecular_visualization.py # 3D visualization tools
├── .streamlit/
│   └── config.toml            # Streamlit configuration
└── README.md                  # This file
```

### Adding New Models

1. Implement model class in `models/`
2. Add model loading to `app.py`
3. Update UI components as needed
4. Test with sample protein sequences

### Contributing

1. Follow existing code structure and naming conventions
2. Ensure models remain under 50M parameters for accessibility
3. Add appropriate error handling and user feedback
4. Test thoroughly with various protein sequences

## License

This project is designed for educational and research purposes. Please ensure compliance with dataset terms of use when accessing external APIs.


## Support

For issues and questions:
1. Check the troubleshooting section above
2. Review error logs in the Streamlit interface
3. Ensure all dependencies are properly installed
4. Verify network connectivity for dataset APIs

## Acknowledgments

- **AlphaFold**: Inspiration for protein structure prediction
- **ESM-2**: Protein language model architecture
- **PDB**: Structural database access
- **BioPython**: Protein analysis tools
- **Streamlit**: Web application framework
