"""
Dataset loaders for protein analysis datasets
Implements loaders for PDB, CB513, BindingDB, ChEMBL, and SCOPe
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import requests
import json
from pathlib import Path
import gzip
import pickle

class DatasetLoader:
    """Base class for dataset loaders"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
    
    def _download_file(self, url: str, filename: str) -> Path:
        """Download file with caching"""
        filepath = self.cache_dir / filename
        if not filepath.exists():
            response = requests.get(url, stream=True)
            response.raise_for_status()
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
        return filepath

class PDBLoader(DatasetLoader):
    """Protein Data Bank (PDB) dataset loader"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        super().__init__(cache_dir)
        self.base_url = "https://files.rcsb.org/download/"
    
    def get_structure_info(self, pdb_id: str) -> Dict[str, Any]:
        """Get structure information for a PDB ID"""
        url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id.upper()}"
        try:
            response = requests.get(url)
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            return {}
    
    def get_sequence_from_pdb(self, pdb_id: str) -> Optional[str]:
        """Extract sequence from PDB structure"""
        url = f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id.upper()}/1"
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            return data.get('entity_poly', {}).get('pdbx_seq_one_letter_code_can')
        except requests.RequestException:
            return None
    
    def get_example_structures(self) -> Dict[str, Dict[str, str]]:
        """Get example protein structures with their sequences"""
        examples = {
            "1UBQ": {"name": "Ubiquitin", "description": "Small regulatory protein"},
            "1LYZ": {"name": "Lysozyme", "description": "Antibacterial enzyme"},
            "1HHO": {"name": "Hemoglobin", "description": "Oxygen transport protein"},
            "1CRN": {"name": "Crambin", "description": "Small plant protein"},
            "2MYO": {"name": "Myoglobin", "description": "Oxygen storage protein"},
        }
        
        for pdb_id, info in examples.items():
            sequence = self.get_sequence_from_pdb(pdb_id)
            if sequence:
                info["sequence"] = sequence
            else:
                # Fallback sequences for demo
                fallback_sequences = {
                    "1UBQ": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
                    "1LYZ": "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
                    "1HHO": "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
                    "1CRN": "TTCCPSIVARSNFNVCRLPGTPEAICATYTGCIIIPGATCPGDYAN",
                    "2MYO": "VLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASEDLKKHGVTVLTALGAILKKKGHHEAELKPLAQSHATKHKIPIKYLEFISEAIIHVLHSRHPGNFGADAQGAMNKALELFRKDIAAKYKELGYQG"
                }
                info["sequence"] = fallback_sequences.get(pdb_id, "")
        
        return examples

class CB513Loader(DatasetLoader):
    """CB513 secondary structure benchmark dataset loader"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        super().__init__(cache_dir)
    
    def generate_cb513_like_data(self, num_samples: int = 100) -> Dict[str, List]:
        """Generate CB513-like synthetic data for demonstration"""
        sequences = []
        structures = []
        
        # Generate realistic protein sequences with known structure patterns
        for i in range(num_samples):
            # Create sequences with realistic secondary structure patterns
            seq_len = np.random.randint(50, 300)
            sequence = ""
            structure = ""
            
            pos = 0
            while pos < seq_len:
                # Randomly choose secondary structure type
                struct_type = np.random.choice(['H', 'E', 'C'], p=[0.3, 0.2, 0.5])
                struct_len = np.random.randint(3, 15)
                
                # Generate amino acids typical for each structure type
                if struct_type == 'H':  # Helix
                    aa_probs = ['A', 'L', 'E', 'K', 'R', 'Q', 'N', 'D', 'S', 'T']
                elif struct_type == 'E':  # Sheet
                    aa_probs = ['V', 'I', 'F', 'Y', 'W', 'L', 'A', 'T', 'G', 'C']
                else:  # Coil
                    aa_probs = ['G', 'P', 'S', 'T', 'N', 'Q', 'D', 'E', 'K', 'R']
                
                for _ in range(min(struct_len, seq_len - pos)):
                    sequence += np.random.choice(aa_probs)
                    structure += struct_type
                    pos += 1
            
            sequences.append(sequence[:seq_len])
            structures.append(structure[:seq_len])
        
        return {
            'sequences': sequences,
            'structures': structures,
            'description': 'CB513-like synthetic secondary structure dataset'
        }

class BindingDBLoader(DatasetLoader):
    """BindingDB dataset loader for protein-ligand binding data"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        super().__init__(cache_dir)
    
    def generate_binding_data(self, num_samples: int = 50) -> Dict[str, List]:
        """Generate synthetic protein-ligand binding data"""
        proteins = []
        ligands = []
        affinities = []
        
        # Common drug-like ligands (simplified SMILES-like representations)
        drug_ligands = [
            "C1=CC=CC=C1",  # Benzene ring
            "CC(=O)O",       # Acetic acid
            "CCO",           # Ethanol
            "C1=CC=C(C=C1)O", # Phenol
            "CC(C)CC(C)(C)C", # Branched alkyl
            "C1=CC=C2C(=C1)C=CC=C2", # Naphthalene
            "C1=CC=C(C=C1)N",  # Aniline
            "C1=CC=C(C=C1)Cl", # Chlorobenzene
        ]
        
        # Generate binding pairs
        for i in range(num_samples):
            # Generate realistic protein sequences (50-200 aa)
            seq_len = np.random.randint(50, 200)
            protein = ''.join(np.random.choice(list('ACDEFGHIKLMNPQRSTVWY'), seq_len))
            
            # Select ligand
            ligand = np.random.choice(drug_ligands)
            
            # Generate realistic binding affinity (pKd values typically 3-12)
            affinity = np.random.normal(7.0, 2.0)
            affinity = max(3.0, min(12.0, affinity))  # Clamp to realistic range
            
            proteins.append(protein)
            ligands.append(ligand)
            affinities.append(round(affinity, 2))
        
        return {
            'proteins': proteins,
            'ligands': ligands,
            'affinities': affinities,
            'description': 'Synthetic protein-ligand binding affinity data'
        }

class ChEMBLLoader(DatasetLoader):
    """ChEMBL bioactive molecules dataset loader"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        super().__init__(cache_dir)
        self.base_url = "https://www.ebi.ac.uk/chembl/api/data"
    
    def search_targets(self, query: str, limit: int = 10) -> List[Dict]:
        """Search ChEMBL targets"""
        try:
            url = f"{self.base_url}/target"
            params = {
                'target_synonym__icontains': query,
                'format': 'json',
                'limit': limit
            }
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            return data.get('targets', [])
        except requests.RequestException:
            return []
    
    def get_sample_bioactive_molecules(self) -> Dict[str, List]:
        """Get sample bioactive molecules data"""
        return {
            'compounds': [
                {'name': 'Aspirin', 'smiles': 'CC(=O)OC1=CC=CC=C1C(=O)O', 'activity': 'Anti-inflammatory'},
                {'name': 'Caffeine', 'smiles': 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'activity': 'Stimulant'},
                {'name': 'Ibuprofen', 'smiles': 'CC(C)CC1=CC=C(C=C1)C(C)C(=O)O', 'activity': 'Analgesic'},
                {'name': 'Penicillin', 'smiles': 'CC1([C@@H](N2[C@H](S1)[C@@H](C2=O)NC(=O)C)C(=O)O)C', 'activity': 'Antibiotic'},
            ],
            'description': 'Sample bioactive molecules from ChEMBL-like data'
        }

class SCOPeLoader(DatasetLoader):
    """SCOPe protein structural classification dataset loader"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        super().__init__(cache_dir)
        self.base_url = "https://scop.berkeley.edu"
    
    def get_scop_classifications(self) -> Dict[str, Dict]:
        """Get SCOP classification examples"""
        return {
            'All alpha proteins': {
                'description': 'Proteins with predominantly alpha-helical structure',
                'examples': ['Globins', 'Cytochromes', 'Four-helix bundles'],
                'fold_types': ['Globin-like', 'Cytochrome c', 'Four-helix bundle']
            },
            'All beta proteins': {
                'description': 'Proteins with predominantly beta-sheet structure',
                'examples': ['Immunoglobulin', 'Cupredoxin', 'Concanavalin A-like'],
                'fold_types': ['Immunoglobulin-like', 'Cupredoxin-like', 'Concanavalin A-like']
            },
            'Alpha and beta proteins (a/b)': {
                'description': 'Proteins with mixed alpha and beta secondary structure',
                'examples': ['TIM barrel', 'Rossmann fold', 'Flavodoxin-like'],
                'fold_types': ['TIM beta/alpha-barrel', 'NAD(P)-binding', 'Flavodoxin-like']
            },
            'Alpha and beta proteins (a+b)': {
                'description': 'Proteins with segregated alpha and beta regions',
                'examples': ['Ferredoxin-like', 'Ribonuclease H-like', 'Lysozyme-like'],
                'fold_types': ['Ferredoxin-like', 'RNase H-like', 'Lysozyme-like']
            }
        }
    
    def generate_classification_data(self, num_samples: int = 100) -> Dict[str, List]:
        """Generate synthetic protein classification data"""
        sequences = []
        families = []
        folds = []
        
        scop_classes = list(self.get_scop_classifications().keys())
        
        for i in range(num_samples):
            # Generate sequence based on structural class
            scop_class = np.random.choice(scop_classes)
            seq_len = np.random.randint(100, 400)
            
            # Bias amino acid composition based on structural class
            if 'All alpha' in scop_class:
                # Alpha proteins favor helix-forming amino acids
                aa_bias = ['A', 'L', 'E', 'K', 'R', 'Q', 'N', 'D', 'S', 'T', 'H', 'M']
            elif 'All beta' in scop_class:
                # Beta proteins favor sheet-forming amino acids
                aa_bias = ['V', 'I', 'F', 'Y', 'W', 'L', 'A', 'T', 'G', 'C', 'R', 'K']
            else:
                # Mixed proteins
                aa_bias = list('ACDEFGHIKLMNPQRSTVWY')
            
            sequence = ''.join(np.random.choice(aa_bias, seq_len))
            
            sequences.append(sequence)
            families.append(scop_class)
            folds.append(f"Fold_{i % 20}")  # Simplified fold assignment
        
        return {
            'sequences': sequences,
            'families': families,
            'folds': folds,
            'description': 'SCOPe-like protein structural classification data'
        }

# Factory function to get dataset loaders
def get_dataset_loader(dataset_name: str) -> DatasetLoader:
    """Get appropriate dataset loader"""
    loaders = {
        'pdb': PDBLoader,
        'cb513': CB513Loader,
        'bindingdb': BindingDBLoader,
        'chembl': ChEMBLLoader,
        'scope': SCOPeLoader
    }
    
    if dataset_name.lower() not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return loaders[dataset_name.lower()]()