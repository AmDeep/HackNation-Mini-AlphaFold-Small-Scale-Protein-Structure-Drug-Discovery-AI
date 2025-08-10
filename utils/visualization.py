import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import List, Dict, Optional

class ProteinVisualizer:
    """Visualization utilities for protein analysis results"""
    
    def __init__(self):
        self.structure_colors = {
            'H': '#FF6B6B',  # Red for helix
            'E': '#4ECDC4',  # Teal for sheet
            'C': '#45B7D1'   # Blue for coil
        }
        
        self.structure_names = {
            'H': 'α-Helix',
            'E': 'β-Sheet',
            'C': 'Coil'
        }
    
    def plot_secondary_structure_sequence(self, sequence: str, structures: List[str]) -> go.Figure:
        """Create a visualization of secondary structure along the sequence"""
        positions = list(range(1, len(sequence) + 1))
        
        fig = go.Figure()
        
        # Group consecutive structures
        current_structure = structures[0]
        start_pos = 0
        
        for i in range(1, len(structures) + 1):
            if i == len(structures) or structures[i] != current_structure:
                # Add segment
                segment_positions = positions[start_pos:i]
                segment_structures = [current_structure] * len(segment_positions)
                
                fig.add_trace(go.Scatter(
                    x=segment_positions,
                    y=[1] * len(segment_positions),
                    mode='lines+markers',
                    name=self.structure_names[current_structure],
                    line=dict(
                        color=self.structure_colors[current_structure],
                        width=8
                    ),
                    marker=dict(
                        size=6,
                        color=self.structure_colors[current_structure]
                    ),
                    showlegend=True if start_pos == 0 or current_structure not in [
                        s for s in structures[:start_pos]
                    ] else False,
                    hovertemplate=f"<b>{self.structure_names[current_structure]}</b><br>" +
                                "Position: %{x}<br>" +
                                f"Residue: {sequence[start_pos] if start_pos < len(sequence) else 'N/A'}<br>" +
                                "<extra></extra>"
                ))
                
                if i < len(structures):
                    current_structure = structures[i]
                    start_pos = i
        
        # Add amino acid sequence as text annotations (sample every 10th position)
        for i in range(0, len(sequence), 10):
            fig.add_annotation(
                x=i + 1,
                y=0.5,
                text=sequence[i],
                showarrow=False,
                font=dict(size=10, color='black'),
                bgcolor='white',
                bordercolor='gray',
                borderwidth=1
            )
        
        fig.update_layout(
            title="Secondary Structure Prediction Along Sequence",
            xaxis_title="Residue Position",
            yaxis_title="",
            yaxis=dict(
                showticklabels=False,
                range=[0, 2]
            ),
            height=300,
            hovermode='x unified'
        )
        
        return fig
    
    def plot_structure_composition(self, composition: Dict[str, float]) -> go.Figure:
        """Create a pie chart of secondary structure composition"""
        labels = [self.structure_names[k[0].upper()] for k in composition.keys()]
        values = [v * 100 for v in composition.values()]
        colors = [self.structure_colors[k[0].upper()] for k in composition.keys()]
        
        fig = go.Figure(data=[go.Pie(
            labels=labels,
            values=values,
            marker_colors=colors,
            textinfo='label+percent',
            textposition='auto',
            hovertemplate="<b>%{label}</b><br>" +
                         "Percentage: %{percent}<br>" +
                         "Count: %{value:.1f}%<br>" +
                         "<extra></extra>"
        )])
        
        fig.update_layout(
            title="Secondary Structure Composition",
            showlegend=True,
            height=400
        )
        
        return fig
    
    def plot_confidence_profile(self, confidence_scores: List[float]) -> go.Figure:
        """Plot confidence scores along the sequence"""
        positions = list(range(1, len(confidence_scores) + 1))
        
        fig = go.Figure()
        
        # Add confidence line
        fig.add_trace(go.Scatter(
            x=positions,
            y=confidence_scores,
            mode='lines+markers',
            name='Confidence',
            line=dict(color='#2E86AB', width=2),
            marker=dict(size=4),
            fill='tonexty',
            fillcolor='rgba(46, 134, 171, 0.2)',
            hovertemplate="Position: %{x}<br>" +
                         "Confidence: %{y:.3f}<br>" +
                         "<extra></extra>"
        ))
        
        # Add average line
        avg_confidence = np.mean(confidence_scores)
        fig.add_hline(
            y=avg_confidence,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Average: {avg_confidence:.3f}"
        )
        
        # Add confidence zones
        fig.add_hrect(y0=0.8, y1=1.0, fillcolor="green", opacity=0.1, 
                     annotation_text="High Confidence", annotation_position="top left")
        fig.add_hrect(y0=0.6, y1=0.8, fillcolor="yellow", opacity=0.1, 
                     annotation_text="Medium Confidence", annotation_position="top left")
        fig.add_hrect(y0=0.0, y1=0.6, fillcolor="red", opacity=0.1, 
                     annotation_text="Low Confidence", annotation_position="top left")
        
        fig.update_layout(
            title="Prediction Confidence Along Sequence",
            xaxis_title="Residue Position",
            yaxis_title="Confidence Score",
            yaxis=dict(range=[0, 1]),
            height=400,
            hovermode='x'
        )
        
        return fig
    
    def plot_family_classification_results(self, top_predictions: List[Dict]) -> go.Figure:
        """Plot protein family classification results"""
        df = pd.DataFrame(top_predictions)
        
        fig = go.Figure(go.Bar(
            x=df['confidence'],
            y=df['name'],
            orientation='h',
            marker_color=px.colors.qualitative.Set3[:len(df)],
            text=[f"{conf:.1%}" for conf in df['confidence']],
            textposition='inside',
            hovertemplate="<b>%{y}</b><br>" +
                         "Confidence: %{x:.3f}<br>" +
                         "<extra></extra>"
        ))
        
        fig.update_layout(
            title="Top 5 Protein Family Predictions",
            xaxis_title="Confidence Score",
            yaxis_title="Protein Family",
            height=400,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        return fig
    
    def plot_binding_affinity_comparison(self, affinities: List[float], 
                                       compounds: List[str]) -> go.Figure:
        """Plot binding affinity comparison for multiple compounds"""
        df = pd.DataFrame({
            'Compound': compounds,
            'Binding_Affinity': affinities,
            'Strength': ['Strong' if af < -6 else 'Moderate' if af < -4 else 'Weak' 
                        for af in affinities]
        })
        
        color_map = {'Strong': 'green', 'Moderate': 'orange', 'Weak': 'red'}
        
        fig = go.Figure(go.Bar(
            x=df['Compound'],
            y=df['Binding_Affinity'],
            marker_color=[color_map[s] for s in df['Strength']],
            text=[f"{af:.1f}" for af in df['Binding_Affinity']],
            textposition='auto',
            hovertemplate="<b>%{x}</b><br>" +
                         "Binding Affinity: %{y:.2f} kcal/mol<br>" +
                         "Strength: %{customdata}<br>" +
                         "<extra></extra>",
            customdata=df['Strength']
        ))
        
        # Add reference lines
        fig.add_hline(y=-6, line_dash="dash", line_color="orange", 
                     annotation_text="Strong binding threshold")
        fig.add_hline(y=-4, line_dash="dash", line_color="red", 
                     annotation_text="Moderate binding threshold")
        
        fig.update_layout(
            title="Binding Affinity Comparison",
            xaxis_title="Compound",
            yaxis_title="Binding Affinity (kcal/mol)",
            height=400
        )
        
        return fig
    
    def plot_sequence_features(self, features: Dict) -> go.Figure:
        """Plot sequence features as a radar chart"""
        # Normalize features for radar chart
        normalized_features = {}
        
        if 'hydrophobic_fraction' in features:
            normalized_features['Hydrophobic'] = features['hydrophobic_fraction']
        if 'charged_fraction' in features:
            normalized_features['Charged'] = features['charged_fraction']
        if 'aromatic_fraction' in features:
            normalized_features['Aromatic'] = features['aromatic_fraction']
        if 'aromaticity' in features:
            normalized_features['Aromaticity'] = features['aromaticity']
        if 'instability_index' in features:
            # Normalize instability index (0-100 scale)
            normalized_features['Stability'] = 1 - min(features['instability_index'], 100) / 100
        
        if not normalized_features:
            # Fallback to basic features
            amino_acid_percent = features.get('amino_acid_percent', {})
            hydrophobic_aas = 'AILMFWV'
            charged_aas = 'DEKR'
            aromatic_aas = 'FWY'
            
            normalized_features = {
                'Hydrophobic': sum(amino_acid_percent.get(aa, 0) for aa in hydrophobic_aas),
                'Charged': sum(amino_acid_percent.get(aa, 0) for aa in charged_aas),
                'Aromatic': sum(amino_acid_percent.get(aa, 0) for aa in aromatic_aas),
                'Polar': amino_acid_percent.get('N', 0) + amino_acid_percent.get('Q', 0) + 
                        amino_acid_percent.get('S', 0) + amino_acid_percent.get('T', 0)
            }
        
        categories = list(normalized_features.keys())
        values = list(normalized_features.values())
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='Sequence Features',
            line_color='blue',
            fillcolor='rgba(0, 100, 255, 0.2)'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max(max(values), 0.5)]
                )),
            showlegend=True,
            title="Protein Sequence Feature Profile",
            height=500
        )
        
        return fig
    
    def plot_batch_analysis_summary(self, results_df: pd.DataFrame) -> go.Figure:
        """Create summary plots for batch analysis results"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Sequence Length Distribution', 'Secondary Structure Composition',
                          'Classification Confidence', 'Molecular Weight Distribution'),
            specs=[[{"type": "histogram"}, {"type": "bar"}],
                   [{"type": "box"}, {"type": "histogram"}]]
        )
        
        # Sequence length distribution
        fig.add_trace(
            go.Histogram(x=results_df['sequence_length'], name='Length', nbinsx=20),
            row=1, col=1
        )
        
        # Secondary structure composition (if available)
        if 'helix_percent' in results_df.columns:
            structure_means = {
                'α-Helix': results_df['helix_percent'].mean(),
                'β-Sheet': results_df['sheet_percent'].mean(),
                'Coil': results_df['coil_percent'].mean()
            }
            
            fig.add_trace(
                go.Bar(x=list(structure_means.keys()), y=list(structure_means.values()),
                      name='Structure', marker_color=['#FF6B6B', '#4ECDC4', '#45B7D1']),
                row=1, col=2
            )
        
        # Classification confidence (if available)
        if 'family_confidence' in results_df.columns:
            fig.add_trace(
                go.Box(y=results_df['family_confidence'], name='Confidence'),
                row=2, col=1
            )
        
        # Molecular weight distribution (estimated)
        if 'sequence_length' in results_df.columns:
            estimated_mw = results_df['sequence_length'] * 110  # Rough estimate
            fig.add_trace(
                go.Histogram(x=estimated_mw, name='Molecular Weight', nbinsx=20),
                row=2, col=2
            )
        
        fig.update_layout(
            title="Batch Analysis Summary",
            height=800,
            showlegend=False
        )
        
        return fig
    
    def create_protein_structure_3d(self, sequence: str, structures: List[str]) -> go.Figure:
        """Create a simplified 3D representation of protein structure"""
        # Generate simplified 3D coordinates
        n_residues = len(sequence)
        
        # Create a helical backbone
        t = np.linspace(0, 4*np.pi, n_residues)
        x = np.cos(t) * 2
        y = np.sin(t) * 2
        z = np.linspace(0, n_residues/10, n_residues)
        
        # Color by secondary structure
        colors = [self.structure_colors[s] for s in structures]
        
        fig = go.Figure(data=[go.Scatter3d(
            x=x, y=y, z=z,
            mode='lines+markers',
            marker=dict(
                size=8,
                color=colors,
                colorscale='Viridis',
                opacity=0.8
            ),
            line=dict(
                color='gray',
                width=4
            ),
            text=[f"Residue {i+1}: {aa} ({self.structure_names[s]})" 
                  for i, (aa, s) in enumerate(zip(sequence, structures))],
            hovertemplate="%{text}<br>" +
                         "Position: (%{x:.2f}, %{y:.2f}, %{z:.2f})<br>" +
                         "<extra></extra>"
        )])
        
        fig.update_layout(
            title="3D Protein Structure Representation",
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y",
                zaxis_title="Z"
            ),
            height=600
        )
        
        return fig
