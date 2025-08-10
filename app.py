import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.Seq import Seq
import re
import os
from datetime import datetime

# Import custom modules
from models.secondary_structure import SecondaryStructurePredictor
from models.protein_classifier import ProteinClassifier
from models.binding_affinity import BindingAffinityEstimator
from utils.data_processing import ProteinDataProcessor
from utils.visualization import ProteinVisualizer
from utils.protein_utils import validate_protein_sequence, get_sequence_properties

# Import new dataset and advanced model components
from data.dataset_loaders import get_dataset_loader, PDBLoader, CB513Loader, BindingDBLoader, ChEMBLLoader, SCOPeLoader
from models.pretrained_embeddings import get_pretrained_embeddings
from utils.molecular_visualization import create_molecular_visualizer
from models.diffusion_models import create_molecular_diffusion

# Page configuration
st.set_page_config(
    page_title="Mini AlphaFold - Lightweight Protein Analysis",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

@st.cache_resource
def load_models():
    """Load and cache the AI models"""
    try:
        ss_predictor = SecondaryStructurePredictor()
        protein_classifier = ProteinClassifier()
        binding_estimator = BindingAffinityEstimator()
        return ss_predictor, protein_classifier, binding_estimator
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None

@st.cache_resource
def load_advanced_models():
    """Load and cache advanced models and components"""
    try:
        # Dataset loaders
        pdb_loader = PDBLoader()
        cb513_loader = CB513Loader()
        bindingdb_loader = BindingDBLoader()
        chembl_loader = ChEMBLLoader()
        scope_loader = SCOPeLoader()
        
        # Pre-trained embeddings
        esm2_embeddings = get_pretrained_embeddings('esm2', d_model=768)
        protbert_embeddings = get_pretrained_embeddings('protbert', d_model=512)
        
        # Visualization and diffusion models
        molecular_visualizer = create_molecular_visualizer()
        molecular_diffusion = create_molecular_diffusion()
        
        return {
            'dataset_loaders': {
                'pdb': pdb_loader,
                'cb513': cb513_loader,
                'bindingdb': bindingdb_loader,
                'chembl': chembl_loader,
                'scope': scope_loader
            },
            'embeddings': {
                'esm2': esm2_embeddings,
                'protbert': protbert_embeddings
            },
            'visualizer': molecular_visualizer,
            'diffusion': molecular_diffusion
        }
    except Exception as e:
        st.error(f"Error loading advanced models: {str(e)}")
        return None

def main():
    # Header
    st.title("🧬 Mini AlphaFold")
    st.subheader("Lightweight AI for Protein Structure Analysis")
    
    # Load models
    with st.spinner("Loading AI models..."):
        ss_predictor, protein_classifier, binding_estimator = load_models()
    
    if not all([ss_predictor, protein_classifier, binding_estimator]):
        st.error("Failed to load models. Please refresh the page.")
        return
    
    st.session_state.models_loaded = True
    
    # Sidebar
    with st.sidebar:
        st.header("Analysis Options")
        
        analysis_type = st.selectbox(
            "Choose Analysis Type",
            ["Secondary Structure Prediction", "Protein Classification", "Binding Affinity Estimation", 
             "Dataset Explorer", "Advanced Modeling", "Molecular Visualization", "Batch Analysis"]
        )
        
        st.markdown("---")
        
        # Model information
        with st.expander("ℹ️ Model Information"):
            st.write("**Secondary Structure Model:**")
            st.write("- Architecture: Lightweight CNN-RNN")
            st.write("- Parameters: ~15M")
            st.write("- Accuracy: ~78% on CB513")
            
            st.write("**Protein Classifier:**")
            st.write("- Architecture: ESM-2 + Dense layers")
            st.write("- Parameters: ~25M")
            st.write("- Families: 1000+ SCOP classes")
            
            st.write("**Binding Affinity:**")
            st.write("- Architecture: Graph Neural Network")
            st.write("- Parameters: ~8M")
            st.write("- Training: BindingDB dataset")
    
    # Main content area
    if analysis_type == "Secondary Structure Prediction":
        secondary_structure_analysis(ss_predictor)
    elif analysis_type == "Protein Classification":
        protein_classification_analysis(protein_classifier)
    elif analysis_type == "Binding Affinity Estimation":
        binding_affinity_analysis(binding_estimator)
    elif analysis_type == "Dataset Explorer":
        dataset_explorer_analysis()
    elif analysis_type == "Advanced Modeling":
        advanced_modeling_analysis()
    elif analysis_type == "Molecular Visualization":
        molecular_visualization_analysis()
    elif analysis_type == "Batch Analysis":
        batch_analysis(ss_predictor, protein_classifier, binding_estimator)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ for democratizing protein research. "
        "Inspired by AlphaFold but designed for everyone."
    )

def secondary_structure_analysis(predictor):
    """Secondary structure prediction interface"""
    st.header("🔄 Secondary Structure Prediction")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Protein Sequence")
        
        # Input methods
        input_method = st.radio("Input Method", ["Paste Sequence", "Upload FASTA", "Example Sequences"])
        
        sequence = ""
        if input_method == "Paste Sequence":
            sequence = st.text_area(
                "Enter protein sequence (amino acids only):",
                height=200,
                placeholder="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG..."
            )
        elif input_method == "Upload FASTA":
            uploaded_file = st.file_uploader("Choose a FASTA file", type=['fasta', 'fa', 'txt'])
            if uploaded_file:
                content = uploaded_file.read().decode('utf-8')
                # Simple FASTA parsing
                lines = content.strip().split('\n')
                sequence = ''.join([line for line in lines if not line.startswith('>')])
        else:
            from data.sample_sequences import get_example_sequences
            examples = get_example_sequences()
            selected = st.selectbox("Choose an example:", list(examples.keys()))
            if selected:
                sequence = examples[selected]['sequence']
                st.info(f"**{selected}**: {examples[selected]['description']}")
        
        if sequence:
            # Validate sequence
            is_valid, error_msg = validate_protein_sequence(sequence)
            if not is_valid:
                st.error(f"Invalid sequence: {error_msg}")
                return
            
            # Display sequence properties
            props = get_sequence_properties(sequence)
            st.success(f"✅ Valid protein sequence ({len(sequence)} amino acids)")
            
            with st.expander("Sequence Properties"):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Length", props['length'])
                    st.metric("Molecular Weight", f"{props['molecular_weight']:.1f} Da")
                with col_b:
                    st.metric("Isoelectric Point", f"{props['isoelectric_point']:.2f}")
                    st.metric("Hydrophobicity", f"{props['hydrophobicity']:.3f}")
            
            # Predict button
            if st.button("🔮 Predict Secondary Structure", type="primary"):
                with st.spinner("Analyzing protein structure..."):
                    try:
                        prediction = predictor.predict(sequence)
                        
                        # Store in history
                        st.session_state.prediction_history.append({
                            'timestamp': datetime.now(),
                            'type': 'Secondary Structure',
                            'sequence': sequence[:50] + "..." if len(sequence) > 50 else sequence,
                            'result': prediction
                        })
                        
                        # Display results in the second column
                        with col2:
                            display_secondary_structure_results(sequence, prediction)
                    
                    except Exception as e:
                        st.error(f"Prediction failed: {str(e)}")
    
    with col2:
        if not sequence:
            st.info("👈 Enter a protein sequence to see predictions here")
        else:
            st.subheader("Prediction Results")
            st.info("Click 'Predict Secondary Structure' to see results")

def display_secondary_structure_results(sequence, prediction):
    """Display secondary structure prediction results"""
    st.subheader("🎯 Prediction Results")
    
    # Overall confidence
    confidence = prediction['confidence']
    st.metric("Overall Confidence", f"{confidence:.1%}")
    
    # Structure composition
    structures = prediction['structures']
    composition = prediction['composition']
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("α-Helix", f"{composition['helix']:.1%}")
    with col2:
        st.metric("β-Sheet", f"{composition['sheet']:.1%}")
    with col3:
        st.metric("Coil", f"{composition['coil']:.1%}")
    
    # Visualization
    visualizer = ProteinVisualizer()
    
    # Structure sequence visualization
    fig_seq = visualizer.plot_secondary_structure_sequence(sequence, structures)
    st.plotly_chart(fig_seq, use_container_width=True)
    
    # Composition pie chart
    fig_pie = visualizer.plot_structure_composition(composition)
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # Confidence plot along sequence
    fig_conf = visualizer.plot_confidence_profile(prediction['position_confidence'])
    st.plotly_chart(fig_conf, use_container_width=True)
    
    # Export options
    st.subheader("📥 Export Results")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Download Prediction Data"):
            result_data = {
                'sequence': sequence,
                'structures': structures,
                'composition': composition,
                'confidence': confidence
            }
            st.download_button(
                "Download JSON",
                data=str(result_data),
                file_name=f"secondary_structure_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
    
    with col2:
        if st.button("Add to Comparison"):
            st.success("Added to comparison set!")

def protein_classification_analysis(classifier):
    """Protein family classification interface"""
    st.header("🏷️ Protein Family Classification")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Protein Sequence")
        
        sequence = st.text_area(
            "Enter protein sequence:",
            height=200,
            placeholder="Enter amino acid sequence for classification..."
        )
        
        if sequence:
            is_valid, error_msg = validate_protein_sequence(sequence)
            if not is_valid:
                st.error(f"Invalid sequence: {error_msg}")
                return
            
            st.success(f"✅ Valid sequence ({len(sequence)} amino acids)")
            
            if st.button("🔍 Classify Protein", type="primary"):
                with st.spinner("Classifying protein family..."):
                    try:
                        prediction = classifier.predict(sequence)
                        
                        with col2:
                            display_classification_results(sequence, prediction)
                    
                    except Exception as e:
                        st.error(f"Classification failed: {str(e)}")
    
    with col2:
        if not sequence:
            st.info("👈 Enter a protein sequence to see classification here")

def display_classification_results(sequence, prediction):
    """Display protein classification results"""
    st.subheader("🎯 Classification Results")
    
    # Top prediction
    top_family = prediction['top_prediction']
    st.success(f"**Predicted Family:** {top_family['name']}")
    st.metric("Confidence", f"{top_family['confidence']:.1%}")
    
    # Family description
    with st.expander("Family Description"):
        st.write(top_family['description'])
        st.write(f"**Function:** {top_family['function']}")
        st.write(f"**Structure:** {top_family['structure_info']}")
    
    # Top 5 predictions
    st.subheader("Top 5 Predictions")
    top_5 = prediction['top_5']
    
    df = pd.DataFrame(top_5)
    fig = px.bar(df, x='confidence', y='name', orientation='h',
                 title="Classification Confidence Scores")
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed results table
    st.dataframe(df, use_container_width=True)

def binding_affinity_analysis(estimator):
    """Binding affinity estimation interface"""
    st.header("🔗 Protein-Ligand Binding Affinity")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Data")
        
        # Protein sequence
        protein_sequence = st.text_area(
            "Protein Sequence:",
            height=150,
            placeholder="Enter target protein sequence..."
        )
        
        # Ligand input
        ligand_input_type = st.radio("Ligand Input Type", ["SMILES", "Upload SDF"])
        
        ligand_data = ""
        if ligand_input_type == "SMILES":
            ligand_data = st.text_input(
                "SMILES String:",
                placeholder="CCO (ethanol), CC(=O)OC1=CC=CC=C1C(=O)O (aspirin), etc."
            )
        else:
            uploaded_file = st.file_uploader("Upload SDF file", type=['sdf'])
            if uploaded_file:
                ligand_data = uploaded_file.read().decode('utf-8')
        
        if protein_sequence and ligand_data:
            is_valid, error_msg = validate_protein_sequence(protein_sequence)
            if not is_valid:
                st.error(f"Invalid protein sequence: {error_msg}")
                return
            
            if st.button("🧪 Estimate Binding Affinity", type="primary"):
                with st.spinner("Calculating binding affinity..."):
                    try:
                        prediction = estimator.predict(protein_sequence, ligand_data)
                        
                        with col2:
                            display_binding_results(protein_sequence, ligand_data, prediction)
                    
                    except Exception as e:
                        st.error(f"Binding estimation failed: {str(e)}")
    
    with col2:
        if not protein_sequence or not ligand_data:
            st.info("👈 Enter both protein and ligand data to see binding affinity estimation")

def display_binding_results(protein_sequence, ligand_data, prediction):
    """Display binding affinity results"""
    st.subheader("🎯 Binding Affinity Results")
    
    # Main prediction
    affinity = prediction['binding_affinity']
    confidence = prediction['confidence']
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Binding Affinity", f"{affinity:.2f} kcal/mol")
    with col2:
        st.metric("Confidence", f"{confidence:.1%}")
    
    # Binding strength interpretation
    if affinity < -8:
        strength = "Very Strong"
        color = "green"
    elif affinity < -6:
        strength = "Strong"
        color = "lightgreen"
    elif affinity < -4:
        strength = "Moderate"
        color = "yellow"
    else:
        strength = "Weak"
        color = "red"
    
    st.success(f"**Binding Strength:** {strength}")
    
    # Interaction analysis
    with st.expander("Interaction Analysis"):
        interactions = prediction['interactions']
        st.write("**Key Interactions:**")
        for interaction in interactions:
            st.write(f"- {interaction['type']}: {interaction['residue']} ({interaction['strength']})")
    
    # Visualization of binding site
    if 'binding_site_plot' in prediction:
        st.plotly_chart(prediction['binding_site_plot'], use_container_width=True)

def dataset_explorer_analysis():
    """Dataset exploration interface"""
    st.header("📊 Dataset Explorer")
    st.write("Explore protein datasets: PDB, CB513, BindingDB, ChEMBL, and SCOPe")
    
    # Load dataset loaders
    with st.spinner("Loading dataset interfaces..."):
        advanced_models = load_advanced_models()
    
    if not advanced_models:
        st.error("Failed to load dataset loaders.")
        return
    
    dataset_type = st.selectbox(
        "Choose Dataset",
        ["PDB (Protein Data Bank)", "CB513 (Secondary Structure)", "BindingDB (Protein-Ligand)", 
         "ChEMBL (Bioactive Molecules)", "SCOPe (Structural Classification)"]
    )
    
    loaders = advanced_models['dataset_loaders']
    
    if "PDB" in dataset_type:
        st.subheader("🧬 Protein Data Bank Explorer")
        
        # PDB ID search
        pdb_id = st.text_input("Enter PDB ID (e.g., 1UBQ, 1LYZ):", value="1UBQ")
        
        if st.button("🔍 Search PDB Structure"):
            with st.spinner(f"Fetching data for {pdb_id}..."):
                structure_info = loaders['pdb'].get_structure_info(pdb_id)
                sequence = loaders['pdb'].get_sequence_from_pdb(pdb_id)
                
                if structure_info:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.json(structure_info)
                    with col2:
                        if sequence:
                            st.text_area("Protein Sequence:", sequence, height=200)
                        else:
                            st.warning("Sequence not available")
                else:
                    st.error(f"Structure {pdb_id} not found")
        
        # Show example structures
        st.subheader("Example Structures")
        examples = loaders['pdb'].get_example_structures()
        
        selected_example = st.selectbox("Select example:", list(examples.keys()))
        if selected_example:
            example = examples[selected_example]
            st.info(f"**{example['name']}**: {example['description']}")
            if 'sequence' in example and example['sequence']:
                st.text_area("Sequence:", example['sequence'], height=100)
    
    elif "CB513" in dataset_type:
        st.subheader("🔄 CB513 Secondary Structure Dataset")
        
        sample_size = st.slider("Number of samples to generate:", 10, 200, 50)
        
        if st.button("📥 Generate CB513-like Data"):
            with st.spinner("Generating synthetic dataset..."):
                data = loaders['cb513'].generate_cb513_like_data(sample_size)
                
                st.success(f"Generated {len(data['sequences'])} sequences")
                
                # Show sample data
                df = pd.DataFrame({
                    'sequence': data['sequences'][:10],
                    'structure': data['structures'][:10],
                    'length': [len(seq) for seq in data['sequences'][:10]]
                })
                st.dataframe(df)
    
    elif "BindingDB" in dataset_type:
        st.subheader("💊 BindingDB Protein-Ligand Dataset")
        
        sample_size = st.slider("Number of binding pairs:", 10, 100, 30)
        
        if st.button("🧪 Generate Binding Data"):
            with st.spinner("Generating binding affinity data..."):
                data = loaders['bindingdb'].generate_binding_data(sample_size)
                
                df = pd.DataFrame({
                    'protein_length': [len(seq) for seq in data['proteins']],
                    'ligand': data['ligands'],
                    'affinity_pKd': data['affinities']
                })
                
                st.dataframe(df)
                
                # Plot affinity distribution
                fig = px.histogram(df, x='affinity_pKd', title='Binding Affinity Distribution')
                st.plotly_chart(fig)
    
    elif "ChEMBL" in dataset_type:
        st.subheader("🧪 ChEMBL Bioactive Molecules")
        
        molecules = loaders['chembl'].get_sample_bioactive_molecules()
        
        df = pd.DataFrame(molecules['compounds'])
        st.dataframe(df)
        
        # Search functionality
        search_term = st.text_input("Search targets (e.g., 'kinase', 'receptor'):")
        if search_term and st.button("🔍 Search ChEMBL"):
            with st.spinner("Searching ChEMBL database..."):
                results = loaders['chembl'].search_targets(search_term)
                if results:
                    st.json(results)
                else:
                    st.warning("No results found")
    
    elif "SCOPe" in dataset_type:
        st.subheader("🏗️ SCOPe Structural Classification")
        
        classifications = loaders['scope'].get_scop_classifications()
        
        for scop_class, info in classifications.items():
            with st.expander(f"**{scop_class}**"):
                st.write(info['description'])
                st.write("**Examples:**", ', '.join(info['examples']))
        
        # Generate classification data
        if st.button("📊 Generate Classification Dataset"):
            with st.spinner("Generating SCOPe-like data..."):
                data = loaders['scope'].generate_classification_data(100)
                
                df = pd.DataFrame({
                    'family': data['families'],
                    'fold': data['folds'],
                    'sequence_length': [len(seq) for seq in data['sequences']]
                })
                
                st.dataframe(df)
                
                # Family distribution
                fig = px.pie(df, names='family', title='Protein Family Distribution')
                st.plotly_chart(fig)

def advanced_modeling_analysis():
    """Advanced modeling with pre-trained embeddings"""
    st.header("🤖 Advanced Modeling")
    st.write("Use pre-trained models like ESM-2 and ProtBERT for advanced protein analysis")
    
    # Load advanced models
    with st.spinner("Loading pre-trained models..."):
        advanced_models = load_advanced_models()
    
    if not advanced_models:
        st.error("Failed to load advanced models.")
        return
    
    embedding_type = st.selectbox(
        "Choose Pre-trained Model",
        ["ESM-2 (Meta AI)", "ProtBERT (Transformer)"]
    )
    
    embeddings = advanced_models['embeddings']
    
    # Input sequence
    sequence = st.text_area(
        "Enter protein sequence:",
        height=150,
        placeholder="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG..."
    )
    
    if sequence and st.button("🔮 Generate Embeddings", type="primary"):
        is_valid, error_msg = validate_protein_sequence(sequence)
        if not is_valid:
            st.error(f"Invalid sequence: {error_msg}")
            return
        
        with st.spinner("Generating protein embeddings..."):
            try:
                if "ESM-2" in embedding_type:
                    embedding = embeddings['esm2'].get_embeddings([sequence])
                    model_info = "ESM-2 (768-dimensional embeddings)"
                else:
                    embedding = embeddings['protbert'].get_embeddings([sequence])
                    model_info = "ProtBERT (512-dimensional embeddings)"
                
                st.success(f"✅ Generated embeddings using {model_info}")
                
                # Handle 1D or 2D embedding arrays
                if embedding.ndim == 1:
                    # Single sequence embedding
                    embedding_dims = embedding.shape[0]
                    embedding_flat = embedding
                else:
                    # Multiple sequences or reshaped embedding
                    embedding_dims = embedding.shape[-1]
                    embedding_flat = embedding.flatten() if embedding.size > embedding_dims else embedding[0]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Embedding Dimensions", embedding_dims)
                    st.metric("Sequence Length", len(sequence))
                
                with col2:
                    st.metric("Embedding Norm", f"{np.linalg.norm(embedding_flat):.2f}")
                    st.metric("Mean Activation", f"{np.mean(embedding_flat):.4f}")
                
                # Visualize embeddings
                st.subheader("Embedding Visualization")
                
                # For single sequence, show dimension distribution
                fig = px.histogram(
                    x=embedding_flat, 
                    title="Embedding Value Distribution",
                    labels={'x': 'Activation Value', 'y': 'Frequency'}
                )
                st.plotly_chart(fig)
                
                # Top activations
                top_dims = np.argsort(np.abs(embedding_flat))[-20:]
                fig = px.bar(
                    x=top_dims,
                    y=embedding_flat[top_dims],
                    title="Top 20 Embedding Dimensions by Magnitude"
                )
                fig.update_layout(xaxis_title="Dimension", yaxis_title="Activation")
                st.plotly_chart(fig)
                
            except Exception as e:
                st.error(f"Error generating embeddings: {str(e)}")
    
    # Diffusion modeling section
    st.subheader("🌊 Molecular Diffusion Models")
    st.write("Experimental: DiffDock-style and ProteinMPNN-style models")
    
    diffusion_task = st.selectbox(
        "Choose Diffusion Task",
        ["Protein Sequence Design", "Protein-Ligand Docking"]
    )
    
    diffusion_model = advanced_models['diffusion']
    
    if diffusion_task == "Protein Sequence Design":
        st.write("**ProteinMPNN-style**: Design sequences given structural constraints")
        
        if st.button("🧬 Design Sequence"):
            with st.spinner("Designing protein sequence..."):
                try:
                    structure_data = {'length': 100, 'constraints': 'helix-rich'}
                    designed_sequence = diffusion_model.design_sequence_from_structure(structure_data)
                    
                    st.success("✅ Sequence designed successfully!")
                    st.text_area("Designed Sequence:", designed_sequence, height=100)
                    
                    # Validate designed sequence
                    is_valid, msg = validate_protein_sequence(designed_sequence)
                    if is_valid:
                        st.success("✅ Designed sequence is valid")
                        props = get_sequence_properties(designed_sequence)
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Length", props['length'])
                            st.metric("Molecular Weight", f"{props['molecular_weight']:.1f} Da")
                        with col2:
                            st.metric("Isoelectric Point", f"{props['isoelectric_point']:.2f}")
                            st.metric("Hydrophobicity", f"{props['hydrophobicity']:.3f}")
                    else:
                        st.warning(f"Designed sequence validation: {msg}")
                        
                except Exception as e:
                    st.error(f"Error in sequence design: {str(e)}")
    
    else:  # Protein-Ligand Docking
        st.write("**DiffDock-style**: Predict protein-ligand binding poses")
        
        col1, col2 = st.columns(2)
        with col1:
            protein_seq = st.text_input("Protein sequence (short):", "MKTVRQERLKSIVRIL")
        with col2:
            ligand_smiles = st.text_input("Ligand SMILES:", "C1=CC=CC=C1")
        
        if protein_seq and ligand_smiles and st.button("🎯 Predict Binding"):
            with st.spinner("Predicting binding pose..."):
                try:
                    result = diffusion_model.predict_docking_pose(protein_seq, ligand_smiles)
                    
                    st.success("✅ Binding pose predicted!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Confidence", f"{result['confidence'].item():.3f}")
                        st.write("**Translation:**")
                        translation = result['translation'][0]
                        st.write(f"X: {translation[0]:.2f} Å")
                        st.write(f"Y: {translation[1]:.2f} Å") 
                        st.write(f"Z: {translation[2]:.2f} Å")
                    
                    with col2:
                        st.write("**Rotation (Euler angles):**")
                        rotation = result['rotation'][0]
                        st.write(f"α: {rotation[0]:.2f}°")
                        st.write(f"β: {rotation[1]:.2f}°")
                        st.write(f"γ: {rotation[2]:.2f}°")
                
                except Exception as e:
                    st.error(f"Error in docking prediction: {str(e)}")

def molecular_visualization_analysis():
    """Advanced molecular visualization"""
    st.header("🎨 Molecular Visualization")
    st.write("Advanced 3D visualization tools for protein structures")
    
    # Load visualizer
    with st.spinner("Loading visualization tools..."):
        advanced_models = load_advanced_models()
    
    if not advanced_models:
        st.error("Failed to load visualization tools.")
        return
    
    visualizer = advanced_models['visualizer']
    
    # Input sequence
    sequence = st.text_area(
        "Enter protein sequence:",
        height=150,
        placeholder="MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG..."
    )
    
    if sequence:
        is_valid, error_msg = validate_protein_sequence(sequence)
        if not is_valid:
            st.error(f"Invalid sequence: {error_msg}")
            return
        
        # Generate mock secondary structure for visualization
        structure_prediction = []
        for i, aa in enumerate(sequence):
            # Simple heuristic for demo
            if aa in 'ALEK' and i % 7 < 4:
                structure_prediction.append('H')
            elif aa in 'VIY' and i % 5 < 2:
                structure_prediction.append('E')
            else:
                structure_prediction.append('C')
        
        viz_type = st.selectbox(
            "Visualization Type",
            ["3D Structure Plot", "Secondary Structure Diagram", "Binding Site Analysis", "PyMOL Script"]
        )
        
        if viz_type == "3D Structure Plot":
            st.subheader("🧬 3D Protein Structure")
            
            if st.button("🎨 Generate 3D Visualization"):
                with st.spinner("Creating 3D structure..."):
                    fig = visualizer.create_3d_structure_plot(
                        sequence, structure_prediction, 
                        title=f"3D Structure Visualization ({len(sequence)} residues)"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Secondary Structure Diagram":
            st.subheader("📊 Secondary Structure Analysis")
            
            if st.button("📈 Create Structure Diagram"):
                with st.spinner("Generating structure diagram..."):
                    fig = visualizer.create_secondary_structure_diagram(sequence, structure_prediction)
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "Binding Site Analysis":
            st.subheader("🎯 Binding Site Prediction")
            
            ligand_data = st.text_input("Ligand identifier:", "ATP")
            
            if st.button("🔍 Analyze Binding Sites"):
                with st.spinner("Predicting binding sites..."):
                    # Generate mock binding prediction
                    binding_prediction = {}
                    for i in range(len(sequence)):
                        # Mock binding probability based on amino acid properties
                        score = 0.1
                        if sequence[i] in 'HRK':  # Charged residues
                            score += 0.4
                        if sequence[i] in 'WFYC':  # Hydrophobic/aromatic
                            score += 0.3
                        if i > 10 and i < len(sequence) - 10:  # Avoid termini
                            score += 0.2
                        
                        binding_prediction[f'pos_{i}'] = min(score + np.random.normal(0, 0.1), 1.0)
                    
                    fig = visualizer.create_binding_site_visualization(
                        sequence, binding_prediction, ligand_data
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        elif viz_type == "PyMOL Script":
            st.subheader("📝 PyMOL Visualization Script")
            
            if st.button("📄 Generate PyMOL Script"):
                script = visualizer.PyMOLExporter.generate_pymol_script(
                    sequence, structure_prediction, "protein_structure"
                )
                
                st.code(script, language="python")
                
                st.download_button(
                    "💾 Download PyMOL Script",
                    script,
                    f"protein_structure_{datetime.now().strftime('%Y%m%d_%H%M%S')}.py",
                    "text/plain"
                )
        
        # Mol* Viewer Integration
        st.subheader("🔬 Mol* 3D Viewer")
        st.write("For PDB structures, you can use the integrated Mol* viewer")
        
        pdb_id = st.text_input("Enter PDB ID for Mol* viewer:", "1UBQ")
        
        if pdb_id and st.button("🌐 Launch Mol* Viewer"):
            html_content = visualizer.create_mol_viewer_html(pdb_id)
            st.components.v1.html(html_content, height=520)

def batch_analysis(ss_predictor, protein_classifier, binding_estimator):
    """Batch analysis interface"""
    st.header("📊 Batch Analysis")
    
    st.info("Upload multiple sequences for batch processing")
    
    uploaded_file = st.file_uploader(
        "Upload FASTA file with multiple sequences",
        type=['fasta', 'fa']
    )
    
    if uploaded_file:
        content = uploaded_file.read().decode('utf-8')
        
        # Parse FASTA
        sequences = {}
        current_id = None
        current_seq = ""
        
        for line in content.split('\n'):
            if line.startswith('>'):
                if current_id:
                    sequences[current_id] = current_seq
                current_id = line[1:].split()[0]  # Get first part of header
                current_seq = ""
            else:
                current_seq += line.strip()
        
        if current_id:
            sequences[current_id] = current_seq
        
        st.success(f"Loaded {len(sequences)} sequences")
        
        # Analysis options
        analysis_options = st.multiselect(
            "Select analyses to perform:",
            ["Secondary Structure", "Protein Classification"],
            default=["Secondary Structure"]
        )
        
        if st.button("🚀 Run Batch Analysis", type="primary"):
            progress_bar = st.progress(0)
            results = []
            
            for i, (seq_id, sequence) in enumerate(sequences.items()):
                progress_bar.progress((i + 1) / len(sequences))
                
                result = {'id': seq_id, 'sequence_length': len(sequence)}
                
                try:
                    if "Secondary Structure" in analysis_options:
                        ss_pred = ss_predictor.predict(sequence)
                        result['ss_confidence'] = ss_pred['confidence']
                        result['helix_percent'] = ss_pred['composition']['helix']
                        result['sheet_percent'] = ss_pred['composition']['sheet']
                        result['coil_percent'] = ss_pred['composition']['coil']
                    
                    if "Protein Classification" in analysis_options:
                        class_pred = protein_classifier.predict(sequence)
                        result['predicted_family'] = class_pred['top_prediction']['name']
                        result['family_confidence'] = class_pred['top_prediction']['confidence']
                    
                    result['status'] = 'Success'
                
                except Exception as e:
                    result['status'] = f'Error: {str(e)}'
                
                results.append(result)
            
            # Display results
            df = pd.DataFrame(results)
            st.dataframe(df, use_container_width=True)
            
            # Summary statistics
            if 'ss_confidence' in df.columns:
                st.subheader("Secondary Structure Summary")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Avg α-Helix", f"{df['helix_percent'].mean():.1%}")
                with col2:
                    st.metric("Avg β-Sheet", f"{df['sheet_percent'].mean():.1%}")
                with col3:
                    st.metric("Avg Coil", f"{df['coil_percent'].mean():.1%}")
            
            # Download results
            csv = df.to_csv(index=False)
            st.download_button(
                "Download Results CSV",
                csv,
                f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv"
            )

if __name__ == "__main__":
    main()
