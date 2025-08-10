# HackNation-Mini-AlphaFold-Small-Scale-Protein-Structure-Drug-Discovery-AI

# Overview

Mini AlphaFold is a lightweight AI system for protein structure analysis that provides accessible computational biology tools without requiring massive computational resources. The system now incorporates industry-standard datasets (PDB, CB513, BindingDB, ChEMBL, SCOPe), pre-trained protein language models (ESM-2, ProtBERT), advanced molecular visualization tools, and experimental diffusion models for protein design. The application focuses on democratizing protein research through an intuitive Streamlit interface while maintaining computational efficiency with models ≤50M parameters.

# User Preferences

Preferred communication style: Simple, everyday language.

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
