"""
Molecular visualization tools for protein structures
Includes web-based visualization with Mol* viewer integration
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import json
import base64

class MolecularVisualizer:
    """Web-based molecular visualization tools"""
    
    def __init__(self):
        self.colors = {
            'H': '#D3D3D3',  # Helix - Light Gray
            'E': '#FFD700',  # Sheet - Gold
            'C': '#FF6B6B',  # Coil - Light Red
            'T': '#98FB98'   # Turn - Pale Green
        }
        
        self.amino_acid_colors = {
            'A': '#C8C8C8', 'R': '#145AFF', 'N': '#00DCDC', 'D': '#E60A0A',
            'C': '#E6E600', 'Q': '#00DCDC', 'E': '#E60A0A', 'G': '#EBEBEB',
            'H': '#8282D2', 'I': '#0F820F', 'L': '#0F820F', 'K': '#145AFF',
            'M': '#E6E600', 'F': '#3232AA', 'P': '#DC9682', 'S': '#FA9600',
            'T': '#FA9600', 'W': '#B45AB4', 'Y': '#3232AA', 'V': '#0F820F'
        }
    
    def create_3d_structure_plot(self, sequence: str, structure_prediction: List[str], 
                               title: str = "3D Protein Structure") -> go.Figure:
        """Create 3D visualization of protein structure"""
        
        # Generate pseudo-3D coordinates based on secondary structure
        coords = self._generate_3d_coordinates(sequence, structure_prediction)
        
        # Create traces for different secondary structures
        fig = go.Figure()
        
        # Group consecutive residues by secondary structure
        groups = self._group_by_structure(structure_prediction)
        
        for struct_type, indices in groups.items():
            if not indices:
                continue
                
            x_coords = [coords[i][0] for i in indices]
            y_coords = [coords[i][1] for i in indices]
            z_coords = [coords[i][2] for i in indices]
            
            fig.add_trace(go.Scatter3d(
                x=x_coords,
                y=y_coords,
                z=z_coords,
                mode='lines+markers',
                marker=dict(
                    size=4,
                    color=self.colors.get(struct_type, '#808080')
                ),
                line=dict(
                    color=self.colors.get(struct_type, '#808080'),
                    width=6
                ),
                name=f'{struct_type} ({self._get_structure_name(struct_type)})',
                hovertemplate='<b>%{text}</b><br>' +
                            'Position: %{marker.size}<br>' +
                            'Secondary Structure: ' + self._get_structure_name(struct_type) +
                            '<extra></extra>',
                text=[f'{sequence[i]}{i+1}' for i in indices]
            ))
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X (Å)',
                yaxis_title='Y (Å)',
                zaxis_title='Z (Å)',
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
            ),
            showlegend=True,
            height=600
        )
        
        return fig
    
    def create_secondary_structure_diagram(self, sequence: str, 
                                         structure_prediction: List[str]) -> go.Figure:
        """Create 2D secondary structure diagram"""
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=['Secondary Structure', 'Amino Acid Sequence', 'Hydrophobicity Profile'],
            row_heights=[0.3, 0.2, 0.5],
            vertical_spacing=0.1
        )
        
        positions = list(range(len(sequence)))
        
        # Secondary structure plot
        structure_colors = [self.colors.get(s, '#808080') for s in structure_prediction]
        
        fig.add_trace(go.Bar(
            x=positions,
            y=[1] * len(positions),
            marker_color=structure_colors,
            name='Secondary Structure',
            showlegend=False,
            hovertemplate='Position: %{x}<br>Structure: %{text}<extra></extra>',
            text=[self._get_structure_name(s) for s in structure_prediction]
        ), row=1, col=1)
        
        # Amino acid sequence
        aa_colors = [self.amino_acid_colors.get(aa, '#808080') for aa in sequence]
        
        fig.add_trace(go.Bar(
            x=positions,
            y=[1] * len(positions),
            marker_color=aa_colors,
            name='Amino Acids',
            showlegend=False,
            hovertemplate='Position: %{x}<br>Amino Acid: %{text}<extra></extra>',
            text=list(sequence)
        ), row=2, col=1)
        
        # Hydrophobicity profile
        hydrophobicity = self._calculate_hydrophobicity(sequence)
        
        fig.add_trace(go.Scatter(
            x=positions,
            y=hydrophobicity,
            mode='lines',
            line=dict(color='blue', width=2),
            name='Hydrophobicity',
            hovertemplate='Position: %{x}<br>Hydrophobicity: %{y:.2f}<extra></extra>'
        ), row=3, col=1)
        
        # Add zero line for hydrophobicity
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)
        
        fig.update_layout(
            title="Protein Secondary Structure Analysis",
            height=800,
            showlegend=True
        )
        
        # Update x-axes
        fig.update_xaxes(title_text="Residue Position", row=3, col=1)
        fig.update_yaxes(title_text="Hydrophobicity", row=3, col=1)
        
        return fig
    
    def create_mol_viewer_html(self, pdb_id: str) -> str:
        """Generate HTML for Mol* viewer integration"""
        
        html_template = f"""
        <div id="molstar-viewer" style="width: 100%; height: 500px; border: 1px solid #ccc;"></div>
        
        <script src="https://molstar.org/viewer/molstar.js"></script>
        <script>
            async function loadMolStar() {{
                const viewer = await molstar.Viewer.create('molstar-viewer', {{
                    layoutIsExpanded: false,
                    layoutShowControls: false,
                    layoutShowRemoteState: false,
                    layoutShowSequence: true,
                    layoutShowLog: false,
                    layoutShowLeftPanel: true,
                }});
                
                await viewer.loadStructureFromUrl(
                    `https://files.rcsb.org/download/{pdb_id.upper()}.pdb`,
                    'pdb'
                );
            }}
            
            loadMolStar();
        </script>
        """
        
        return html_template
    
    def create_binding_site_visualization(self, protein_sequence: str, 
                                        binding_prediction: Dict[str, float],
                                        ligand_data: str) -> go.Figure:
        """Visualize protein-ligand binding sites"""
        
        positions = list(range(len(protein_sequence)))
        binding_scores = [binding_prediction.get(f'pos_{i}', 0.0) for i in positions]
        
        # Create color scale based on binding probability
        colors = px.colors.sequential.Reds
        
        fig = go.Figure()
        
        # Binding probability heatmap
        fig.add_trace(go.Scatter(
            x=positions,
            y=binding_scores,
            mode='markers+lines',
            marker=dict(
                size=8,
                color=binding_scores,
                colorscale='Reds',
                colorbar=dict(title="Binding Probability"),
                cmin=0,
                cmax=1
            ),
            line=dict(color='rgba(255,0,0,0.3)', width=2),
            name='Binding Probability',
            hovertemplate='Position: %{x}<br>' +
                        'Amino Acid: %{text}<br>' +
                        'Binding Probability: %{y:.3f}<extra></extra>',
            text=list(protein_sequence)
        ))
        
        # Highlight high-probability binding sites
        high_binding_indices = [i for i, score in enumerate(binding_scores) if score > 0.7]
        if high_binding_indices:
            fig.add_trace(go.Scatter(
                x=high_binding_indices,
                y=[binding_scores[i] for i in high_binding_indices],
                mode='markers',
                marker=dict(
                    size=12,
                    color='red',
                    symbol='star',
                    line=dict(color='darkred', width=2)
                ),
                name='High Binding Sites',
                showlegend=True
            ))
        
        fig.update_layout(
            title=f"Protein-Ligand Binding Site Prediction<br><sub>Ligand: {ligand_data}</sub>",
            xaxis_title="Residue Position",
            yaxis_title="Binding Probability",
            height=500,
            showlegend=True
        )
        
        return fig
    
    def _generate_3d_coordinates(self, sequence: str, 
                               structure_prediction: List[str]) -> List[Tuple[float, float, float]]:
        """Generate pseudo-3D coordinates for visualization"""
        coords = []
        
        x, y, z = 0.0, 0.0, 0.0
        direction = np.array([1.0, 0.0, 0.0])
        
        for i, struct_type in enumerate(structure_prediction):
            if struct_type == 'H':  # Helix
                # Helical parameters
                angle = i * 100 * np.pi / 180  # 100 degrees per residue
                radius = 2.3
                rise = 1.5
                
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
                z += rise
                
            elif struct_type == 'E':  # Sheet
                # Extended conformation
                x += 3.8  # C-alpha distance in extended chain
                y += np.random.normal(0, 0.5)  # Small random displacement
                z += np.random.normal(0, 0.3)
                
            else:  # Coil
                # Random walk with constraints
                direction += np.random.normal(0, 0.3, 3)
                direction = direction / np.linalg.norm(direction)
                
                step = 3.8 * direction
                x += step[0]
                y += step[1]
                z += step[2]
            
            coords.append((x, y, z))
        
        return coords
    
    def _group_by_structure(self, structure_prediction: List[str]) -> Dict[str, List[int]]:
        """Group consecutive residues by secondary structure"""
        groups = {'H': [], 'E': [], 'C': [], 'T': []}
        
        current_struct = None
        current_group = []
        
        for i, struct in enumerate(structure_prediction):
            if struct != current_struct:
                if current_group and current_struct:
                    groups[current_struct].extend(current_group)
                current_struct = struct
                current_group = [i]
            else:
                current_group.append(i)
        
        # Add final group
        if current_group and current_struct:
            groups[current_struct].extend(current_group)
        
        return groups
    
    def _get_structure_name(self, struct_code: str) -> str:
        """Get full name for secondary structure code"""
        names = {
            'H': 'Alpha Helix',
            'E': 'Beta Sheet',
            'C': 'Coil',
            'T': 'Turn'
        }
        return names.get(struct_code, 'Unknown')
    
    def _calculate_hydrophobicity(self, sequence: str) -> List[float]:
        """Calculate hydrophobicity profile using Kyte-Doolittle scale"""
        hydrophobicity_scale = {
            'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
            'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
            'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
            'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
        }
        
        return [hydrophobicity_scale.get(aa, 0.0) for aa in sequence]

class PyMOLExporter:
    """Export structures for PyMOL visualization"""
    
    @staticmethod
    def generate_pymol_script(sequence: str, structure_prediction: List[str], 
                            filename: str = "protein_structure") -> str:
        """Generate PyMOL script for structure visualization"""
        
        script = f"""
# PyMOL script for {filename}
# Generated by Mini AlphaFold

# Clear workspace
delete all

# Create pseudo structure
from pymol import cmd
import numpy as np

# Amino acid sequence
sequence = "{sequence}"
structure = "{structure_prediction}"

# Generate coordinates (simplified)
coords = []
x, y, z = 0.0, 0.0, 0.0

for i, (aa, ss) in enumerate(zip(sequence, structure)):
    if ss == 'H':  # Helix
        angle = i * 100 * 3.14159 / 180
        x = 2.3 * np.cos(angle)
        y = 2.3 * np.sin(angle)
        z += 1.5
    elif ss == 'E':  # Sheet
        x += 3.8
        y += 0.1 * (i % 2 - 0.5)
    else:  # Coil
        x += 3.8 * np.cos(i * 0.3)
        y += 3.8 * np.sin(i * 0.3)
        z += 0.2
    
    coords.append([x, y, z])

# Color by secondary structure
cmd.set("cartoon_color", "gray", "all")
cmd.color("red", "ss h")      # Helices in red
cmd.color("yellow", "ss s")   # Sheets in yellow  
cmd.color("green", "ss l")    # Loops in green

# Set representation
cmd.show("cartoon")
cmd.hide("lines")

# Zoom to fit
cmd.zoom()

# Save session
cmd.save("{filename}.pse")
"""
        return script

def create_molecular_visualizer() -> MolecularVisualizer:
    """Factory function to create molecular visualizer"""
    return MolecularVisualizer()