import re
from typing import Tuple, Dict, List, Optional
import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis

def validate_protein_sequence(sequence: str) -> Tuple[bool, str]:
    """Validate protein sequence format and content"""
    if not sequence:
        return False, "Empty sequence"
    
    # Clean sequence thoroughly - remove whitespace, newlines, and convert to uppercase
    sequence = re.sub(r'\s+', '', sequence.upper())
    
    # Remove any FASTA header lines if present
    if '>' in sequence:
        lines = sequence.split('\n')
        sequence = ''.join([line for line in lines if not line.startswith('>')])
        sequence = re.sub(r'\s+', '', sequence)
    
    # Check minimum length
    if len(sequence) < 3:
        return False, "Sequence too short (minimum 3 amino acids)"
    
    # Check maximum length (computational limit)
    if len(sequence) > 5000:
        return False, "Sequence too long (maximum 5000 amino acids)"
    
    # Valid amino acid codes (standard 20 + some common extensions)
    valid_amino_acids = set('ACDEFGHIKLMNPQRSTVWYX')  # Added X for unknown
    
    # Check for invalid characters
    invalid_chars = set(sequence) - valid_amino_acids
    if invalid_chars:
        return False, f"Invalid amino acid codes: {', '.join(sorted(invalid_chars))}"
    
    # Check for unusual patterns that might indicate errors
    if sequence.count('X') > len(sequence) * 0.1:
        return False, "Too many unknown residues (X)"
    
    # Check for repetitive sequences (might indicate low complexity)
    if len(set(sequence)) < 3:
        return False, "Sequence has very low complexity"
    
    return True, "Valid protein sequence"

def get_sequence_properties(sequence: str) -> Dict:
    """Calculate basic sequence properties"""
    try:
        # Use BioPython for comprehensive analysis
        analysis = ProteinAnalysis(sequence)
        
        properties = {
            'length': len(sequence),
            'molecular_weight': analysis.molecular_weight(),
            'isoelectric_point': analysis.isoelectric_point(),
            'hydrophobicity': analysis.gravy(),
            'aromaticity': analysis.aromaticity(),
            'instability_index': analysis.instability_index(),
            'amino_acid_composition': analysis.get_amino_acids_percent(),
            'secondary_structure_fraction': analysis.secondary_structure_fraction()
        }
        
        return properties
        
    except Exception:
        # Fallback to basic calculations if BioPython fails
        return _calculate_basic_properties(sequence)

def _calculate_basic_properties(sequence: str) -> Dict:
    """Calculate basic properties without BioPython dependencies"""
    length = len(sequence)
    
    # Count amino acids
    aa_counts = {}
    for aa in sequence:
        aa_counts[aa] = aa_counts.get(aa, 0) + 1
    
    # Calculate composition
    aa_composition = {aa: count/length for aa, count in aa_counts.items()}
    
    # Hydrophobicity scale (Kyte-Doolittle)
    hydrophobicity_scale = {
        'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
        'E': -3.5, 'Q': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
        'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
        'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
    }
    
    hydrophobicity = sum(hydrophobicity_scale.get(aa, 0) for aa in sequence) / length
    
    # Aromatic residues
    aromatic_residues = 'FWY'
    aromaticity = sum(aa_counts.get(aa, 0) for aa in aromatic_residues) / length
    
    # Rough molecular weight estimate
    avg_aa_weight = 110  # Average amino acid molecular weight
    molecular_weight = length * avg_aa_weight
    
    return {
        'length': length,
        'molecular_weight': molecular_weight,
        'hydrophobicity': hydrophobicity,
        'aromaticity': aromaticity,
        'amino_acid_composition': aa_composition,
        'isoelectric_point': 7.0,  # Placeholder
        'instability_index': 40.0  # Placeholder
    }

def parse_fasta_string(fasta_content: str) -> Dict[str, str]:
    """Parse FASTA format string and return sequences"""
    sequences = {}
    current_id = None
    current_sequence = []
    
    for line in fasta_content.strip().split('\n'):
        line = line.strip()
        if line.startswith('>'):
            # Save previous sequence
            if current_id is not None:
                sequences[current_id] = ''.join(current_sequence)
            
            # Start new sequence
            current_id = line[1:].split()[0]  # Take first part of header
            current_sequence = []
        elif line:
            # Add sequence line (remove non-amino acid characters)
            clean_line = re.sub(r'[^ACDEFGHIKLMNPQRSTVWY]', '', line.upper())
            current_sequence.append(clean_line)
    
    # Save last sequence
    if current_id is not None:
        sequences[current_id] = ''.join(current_sequence)
    
    return sequences

def calculate_similarity(seq1: str, seq2: str) -> float:
    """Calculate sequence similarity using simple identity"""
    if len(seq1) != len(seq2):
        # Align to shorter sequence length
        min_len = min(len(seq1), len(seq2))
        seq1 = seq1[:min_len]
        seq2 = seq2[:min_len]
    
    if not seq1 or not seq2:
        return 0.0
    
    matches = sum(1 for a, b in zip(seq1, seq2) if a == b)
    return matches / len(seq1)

def find_motifs(sequence: str, motifs: List[str]) -> Dict[str, List[int]]:
    """Find motif occurrences in sequence"""
    found_motifs = {}
    
    for motif in motifs:
        positions = []
        start = 0
        while True:
            pos = sequence.find(motif, start)
            if pos == -1:
                break
            positions.append(pos)
            start = pos + 1
        
        if positions:
            found_motifs[motif] = positions
    
    return found_motifs

def get_common_motifs() -> Dict[str, str]:
    """Return dictionary of common protein motifs"""
    return {
        'Nuclear localization signal': 'PKKKRKV',
        'RGD motif': 'RGD',
        'EF-hand calcium binding': 'DXDXDGXIXE',
        'Zinc finger': 'CXXCXXXXHXXXH',
        'Leucine zipper': 'LXXXXLX',
        'Death domain': 'ETDL',
        'PDZ domain': 'GLGF',
        'SH2 domain': 'YXXP',
        'SH3 domain': 'PXXP'
    }

def analyze_composition(sequence: str) -> Dict[str, float]:
    """Analyze amino acid composition and properties"""
    length = len(sequence)
    if length == 0:
        return {}
    
    # Count by chemical properties
    hydrophobic = 'AILMFWV'
    polar = 'NQST'
    charged_positive = 'RK'
    charged_negative = 'DE'
    aromatic = 'FWY'
    sulfur_containing = 'CM'
    hydroxyl_containing = 'STY'
    
    composition = {
        'hydrophobic': sum(1 for aa in sequence if aa in hydrophobic) / length,
        'polar': sum(1 for aa in sequence if aa in polar) / length,
        'positively_charged': sum(1 for aa in sequence if aa in charged_positive) / length,
        'negatively_charged': sum(1 for aa in sequence if aa in charged_negative) / length,
        'aromatic': sum(1 for aa in sequence if aa in aromatic) / length,
        'sulfur_containing': sum(1 for aa in sequence if aa in sulfur_containing) / length,
        'hydroxyl_containing': sum(1 for aa in sequence if aa in hydroxyl_containing) / length
    }
    
    return composition

def predict_disorder_regions(sequence: str) -> List[Tuple[int, int]]:
    """Predict intrinsically disordered regions using simple rules"""
    disorder_regions = []
    window_size = 10
    disorder_threshold = 0.6
    
    # Disorder-promoting residues
    disorder_residues = 'GSPQKEARN'
    
    for i in range(len(sequence) - window_size + 1):
        window = sequence[i:i + window_size]
        disorder_score = sum(1 for aa in window if aa in disorder_residues) / window_size
        
        if disorder_score >= disorder_threshold:
            # Start of disorder region
            start = i
            # Extend while disorder score remains high
            j = i + window_size
            while j < len(sequence):
                extended_window = sequence[j-window_size:j]
                extended_score = sum(1 for aa in extended_window if aa in disorder_residues) / window_size
                if extended_score < disorder_threshold:
                    break
                j += 1
            
            disorder_regions.append((start, j))
            i = j  # Skip past this region
    
    # Merge overlapping regions
    merged_regions = []
    for start, end in disorder_regions:
        if merged_regions and start <= merged_regions[-1][1]:
            # Extend previous region
            merged_regions[-1] = (merged_regions[-1][0], max(end, merged_regions[-1][1]))
        else:
            merged_regions.append((start, end))
    
    return merged_regions

def estimate_fold_class(sequence: str) -> str:
    """Estimate protein fold class based on composition"""
    composition = analyze_composition(sequence)
    
    # Simple rules for fold classification
    if composition['hydrophobic'] > 0.4:
        if composition['aromatic'] > 0.1:
            return "All-alpha (membrane protein)"
        else:
            return "All-alpha"
    elif composition['hydrophobic'] < 0.25:
        return "All-beta"
    else:
        return "Alpha/beta"

def generate_random_sequence(length: int, composition: Optional[Dict[str, float]] = None) -> str:
    """Generate a random protein sequence with specified composition"""
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    
    if composition is None:
        # Use natural frequencies
        frequencies = [0.0825, 0.0553, 0.0406, 0.0546, 0.0137, 0.0674, 0.0393, 
                      0.0708, 0.0227, 0.0596, 0.0966, 0.0584, 0.0242, 0.0386, 
                      0.0470, 0.0656, 0.0534, 0.0108, 0.0292, 0.0686]
    else:
        # Convert composition to frequencies
        frequencies = []
        for aa in amino_acids:
            if aa in composition:
                frequencies.append(composition[aa])
            else:
                frequencies.append(0.05)  # Default frequency
        
        # Normalize
        total = sum(frequencies)
        frequencies = [f/total for f in frequencies]
    
    # Generate sequence
    sequence = np.random.choice(list(amino_acids), size=length, p=frequencies)
    return ''.join(sequence)

def clean_sequence(sequence: str) -> str:
    """Clean and standardize protein sequence"""
    # Remove whitespace and convert to uppercase
    cleaned = re.sub(r'\s+', '', sequence.upper())
    
    # Remove non-amino acid characters except X (unknown)
    cleaned = re.sub(r'[^ACDEFGHIKLMNPQRSTVWYX]', '', cleaned)
    
    # Replace ambiguous amino acids
    replacements = {
        'B': 'N',  # Asparagine or Aspartic acid -> Asparagine
        'Z': 'Q',  # Glutamine or Glutamic acid -> Glutamine
        'J': 'L',  # Leucine or Isoleucine -> Leucine
        'U': 'C',  # Selenocysteine -> Cysteine
        'O': 'K'   # Pyrrolysine -> Lysine
    }
    
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    
    return cleaned

def split_sequence_into_domains(sequence: str, domain_size: int = 100) -> List[str]:
    """Split long sequence into overlapping domains for analysis"""
    if len(sequence) <= domain_size:
        return [sequence]
    
    domains = []
    overlap = domain_size // 4  # 25% overlap
    
    for i in range(0, len(sequence) - overlap, domain_size - overlap):
        end = min(i + domain_size, len(sequence))
        domains.append(sequence[i:end])
        
        if end >= len(sequence):
            break
    
    return domains
