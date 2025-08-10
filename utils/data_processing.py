import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
import requests
import os
import gzip
from io import StringIO
import re

class ProteinDataProcessor:
    """Data processing utilities for protein sequences and structures"""
    
    def __init__(self):
        self.amino_acids = set('ACDEFGHIKLMNPQRSTVWY')
        self.structure_codes = {'H': 'Helix', 'E': 'Sheet', 'C': 'Coil'}
    
    def load_cb513_dataset(self, cache_dir: str = "data/cache") -> Tuple[List[str], List[List[str]]]:
        """Load CB513 secondary structure dataset"""
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "cb513_processed.npz")
        
        if os.path.exists(cache_file):
            data = np.load(cache_file, allow_pickle=True)
            return data['sequences'].tolist(), data['structures'].tolist()
        
        # Generate synthetic CB513-like data for demonstration
        sequences, structures = self._generate_synthetic_cb513()
        
        # Cache the data
        np.savez(cache_file, sequences=sequences, structures=structures)
        return sequences, structures
    
    def _generate_synthetic_cb513(self) -> Tuple[List[str], List[List[str]]]:
        """Generate synthetic protein data similar to CB513 dataset"""
        sequences = []
        structures = []
        
        # Create 500 synthetic protein sequences
        for i in range(500):
            # Generate sequence length between 50-300 residues
            length = np.random.randint(50, 301)
            
            # Generate amino acid sequence with realistic composition
            sequence = self._generate_realistic_sequence(length)
            sequences.append(sequence)
            
            # Generate corresponding secondary structure
            structure = self._generate_secondary_structure(sequence)
            structures.append(structure)
        
        return sequences, structures
    
    def _generate_realistic_sequence(self, length: int) -> str:
        """Generate a realistic amino acid sequence"""
        # Realistic amino acid frequencies in proteins
        aa_frequencies = {
            'A': 0.0825, 'R': 0.0553, 'N': 0.0406, 'D': 0.0546, 'C': 0.0137,
            'E': 0.0674, 'Q': 0.0393, 'G': 0.0708, 'H': 0.0227, 'I': 0.0596,
            'L': 0.0966, 'K': 0.0584, 'M': 0.0242, 'F': 0.0386, 'P': 0.0470,
            'S': 0.0656, 'T': 0.0534, 'W': 0.0108, 'Y': 0.0292, 'V': 0.0686
        }
        
        amino_acids = list(aa_frequencies.keys())
        weights = list(aa_frequencies.values())
        
        sequence = np.random.choice(amino_acids, size=length, p=weights)
        return ''.join(sequence)
    
    def _generate_secondary_structure(self, sequence: str) -> List[str]:
        """Generate secondary structure labels for a sequence"""
        structure = []
        
        # Simple rules for secondary structure assignment
        i = 0
        while i < len(sequence):
            aa = sequence[i]
            
            # Helix-forming propensities
            if aa in 'AEHKLMQR':
                # Generate helix of length 4-12
                helix_length = min(np.random.randint(4, 13), len(sequence) - i)
                structure.extend(['H'] * helix_length)
                i += helix_length
            
            # Sheet-forming propensities
            elif aa in 'BFIVWY':
                # Generate sheet of length 3-8
                sheet_length = min(np.random.randint(3, 9), len(sequence) - i)
                structure.extend(['E'] * sheet_length)
                i += sheet_length
            
            # Default to coil
            else:
                coil_length = min(np.random.randint(1, 5), len(sequence) - i)
                structure.extend(['C'] * coil_length)
                i += coil_length
        
        # Ensure structure matches sequence length
        return structure[:len(sequence)]
    
    def load_pdb_data(self, pdb_ids: List[str], cache_dir: str = "data/cache") -> Dict[str, Dict]:
        """Load protein structure data from PDB"""
        os.makedirs(cache_dir, exist_ok=True)
        pdb_data = {}
        
        for pdb_id in pdb_ids:
            cache_file = os.path.join(cache_dir, f"{pdb_id.lower()}.json")
            
            if os.path.exists(cache_file):
                # Load from cache
                import json
                with open(cache_file, 'r') as f:
                    pdb_data[pdb_id] = json.load(f)
            else:
                # Fetch from PDB (or generate synthetic data)
                try:
                    data = self._fetch_pdb_data(pdb_id)
                    pdb_data[pdb_id] = data
                    
                    # Cache the data
                    import json
                    with open(cache_file, 'w') as f:
                        json.dump(data, f)
                        
                except Exception as e:
                    print(f"Failed to fetch PDB {pdb_id}: {e}")
                    continue
        
        return pdb_data
    
    def _fetch_pdb_data(self, pdb_id: str) -> Dict:
        """Fetch PDB data (simplified for demonstration)"""
        # In a real implementation, this would fetch from RCSB PDB
        # For now, generate synthetic data
        
        sequence = self._generate_realistic_sequence(np.random.randint(100, 400))
        structure = self._generate_secondary_structure(sequence)
        
        return {
            'pdb_id': pdb_id,
            'sequence': sequence,
            'secondary_structure': structure,
            'resolution': round(np.random.uniform(1.5, 3.0), 2),
            'method': np.random.choice(['X-RAY DIFFRACTION', 'NMR', 'ELECTRON MICROSCOPY']),
            'organism': 'Homo sapiens'
        }
    
    def parse_fasta(self, fasta_content: str) -> Dict[str, str]:
        """Parse FASTA format content"""
        sequences = {}
        current_id = None
        current_seq = []
        
        for line in fasta_content.strip().split('\n'):
            if line.startswith('>'):
                # Save previous sequence
                if current_id is not None:
                    sequences[current_id] = ''.join(current_seq)
                
                # Start new sequence
                current_id = line[1:].split()[0]  # Get ID before first space
                current_seq = []
            else:
                # Add to current sequence
                clean_line = ''.join([c for c in line.upper() if c in self.amino_acids])
                current_seq.append(clean_line)
        
        # Save last sequence
        if current_id is not None:
            sequences[current_id] = ''.join(current_seq)
        
        return sequences
    
    def validate_sequences(self, sequences: List[str]) -> List[Tuple[bool, str]]:
        """Validate multiple protein sequences"""
        results = []
        for seq in sequences:
            is_valid, message = self._validate_single_sequence(seq)
            results.append((is_valid, message))
        return results
    
    def _validate_single_sequence(self, sequence: str) -> Tuple[bool, str]:
        """Validate a single protein sequence"""
        if not sequence:
            return False, "Empty sequence"
        
        if len(sequence) < 3:
            return False, "Sequence too short (minimum 3 residues)"
        
        invalid_chars = set(sequence.upper()) - self.amino_acids
        if invalid_chars:
            return False, f"Invalid amino acids: {', '.join(invalid_chars)}"
        
        if len(sequence) > 5000:
            return False, "Sequence too long (maximum 5000 residues)"
        
        return True, "Valid sequence"
    
    def calculate_sequence_features(self, sequence: str) -> Dict:
        """Calculate various sequence features"""
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
        
        try:
            analyzer = ProteinAnalysis(sequence)
            
            features = {
                'length': len(sequence),
                'molecular_weight': analyzer.molecular_weight(),
                'isoelectric_point': analyzer.isoelectric_point(),
                'instability_index': analyzer.instability_index(),
                'gravy': analyzer.gravy(),  # Hydrophobicity
                'aromaticity': analyzer.aromaticity(),
                'amino_acid_percent': analyzer.get_amino_acids_percent(),
                'secondary_structure_fraction': analyzer.secondary_structure_fraction()
            }
            
            return features
            
        except Exception as e:
            # Fallback to simple calculations
            return self._simple_sequence_features(sequence)
    
    def _simple_sequence_features(self, sequence: str) -> Dict:
        """Simple sequence feature calculation without BioPython"""
        length = len(sequence)
        
        # Count amino acids
        aa_counts = {}
        for aa in sequence:
            aa_counts[aa] = aa_counts.get(aa, 0) + 1
        
        # Calculate percentages
        aa_percent = {aa: count/length for aa, count in aa_counts.items()}
        
        # Hydrophobic residues
        hydrophobic = 'AILMFWV'
        hydrophobic_count = sum(aa_counts.get(aa, 0) for aa in hydrophobic)
        
        # Charged residues
        charged = 'DEKR'
        charged_count = sum(aa_counts.get(aa, 0) for aa in charged)
        
        # Aromatic residues
        aromatic = 'FWY'
        aromatic_count = sum(aa_counts.get(aa, 0) for aa in aromatic)
        
        return {
            'length': length,
            'molecular_weight': length * 110,  # Rough estimate
            'hydrophobic_fraction': hydrophobic_count / length,
            'charged_fraction': charged_count / length,
            'aromatic_fraction': aromatic_count / length,
            'amino_acid_percent': aa_percent
        }
    
    def preprocess_for_model(self, sequences: List[str], max_length: int = 512) -> np.ndarray:
        """Preprocess sequences for model input"""
        # Amino acid to index mapping
        aa_to_idx = {aa: i for i, aa in enumerate('ACDEFGHIKLMNPQRSTVWY')}
        
        processed = []
        for seq in sequences:
            # Convert to indices
            indices = [aa_to_idx.get(aa, 0) for aa in seq.upper()]
            
            # Truncate or pad
            if len(indices) > max_length:
                indices = indices[:max_length]
            else:
                indices.extend([0] * (max_length - len(indices)))
            
            processed.append(indices)
        
        return np.array(processed)
    
    def create_training_splits(self, sequences: List[str], labels: List, 
                             train_ratio: float = 0.8) -> Tuple[List, List, List, List]:
        """Create training and validation splits"""
        n_samples = len(sequences)
        indices = np.random.permutation(n_samples)
        
        split_idx = int(n_samples * train_ratio)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_sequences = [sequences[i] for i in train_indices]
        val_sequences = [sequences[i] for i in val_indices]
        train_labels = [labels[i] for i in train_indices]
        val_labels = [labels[i] for i in val_indices]
        
        return train_sequences, val_sequences, train_labels, val_labels
    
    def load_binding_data(self, cache_dir: str = "data/cache") -> Tuple[List[str], List[str], List[float]]:
        """Load protein-ligand binding affinity data"""
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "binding_data.npz")
        
        if os.path.exists(cache_file):
            data = np.load(cache_file, allow_pickle=True)
            return data['proteins'].tolist(), data['ligands'].tolist(), data['affinities'].tolist()
        
        # Generate synthetic binding data
        proteins, ligands, affinities = self._generate_synthetic_binding_data()
        
        # Cache the data
        np.savez(cache_file, proteins=proteins, ligands=ligands, affinities=affinities)
        return proteins, ligands, affinities
    
    def _generate_synthetic_binding_data(self) -> Tuple[List[str], List[str], List[float]]:
        """Generate synthetic protein-ligand binding data"""
        proteins = []
        ligands = []
        affinities = []
        
        # Common drug-like SMILES patterns
        drug_smiles = [
            "CCO",  # Ethanol
            "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
            "CC1=CC=C(C=C1)C2=CC(=NN2C3=CC=C(C=C3)S(=O)(=O)N)C(F)(F)F",  # Celecoxib-like
            "CN1CCN(CC1)C2=C(C=C3C(=C2)N=CN=C3NC4=CC(=C(C=C4)F)Cl)OC",  # Gefitinib-like
            "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen-like
        ]
        
        for i in range(1000):
            # Generate protein sequence
            protein = self._generate_realistic_sequence(np.random.randint(50, 300))
            proteins.append(protein)
            
            # Choose a ligand
            ligand = np.random.choice(drug_smiles)
            ligands.append(ligand)
            
            # Generate binding affinity (-12 to 0 kcal/mol)
            affinity = np.random.uniform(-12, 0)
            affinities.append(affinity)
        
        return proteins, ligands, affinities
