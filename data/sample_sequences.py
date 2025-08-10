def get_example_sequences():
    """Return example protein sequences for demonstration"""
    return {
        "Human Insulin": {
            "sequence": "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN",
            "description": "Human insulin precursor - hormone regulating glucose metabolism",
            "function": "Hormone signaling",
            "length": 110
        },
        
        "Hemoglobin Alpha": {
            "sequence": "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR",
            "description": "Human hemoglobin alpha chain - oxygen transport protein",
            "function": "Oxygen transport",
            "length": 142
        },
        
        "Lysozyme": {
            "sequence": "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
            "description": "Human lysozyme - antimicrobial enzyme that cleaves peptidoglycan",
            "function": "Antimicrobial enzyme",
            "length": 130
        },
        
        "Green Fluorescent Protein": {
            "sequence": "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK",
            "description": "Green fluorescent protein from Aequorea victoria - widely used fluorescent marker",
            "function": "Fluorescent marker",
            "length": 238
        },
        
        "p53 Tumor Suppressor": {
            "sequence": "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD",
            "description": "Human p53 tumor suppressor protein - cell cycle checkpoint and DNA damage response",
            "function": "Tumor suppression",
            "length": 393
        },
        
        "Myoglobin": {
            "sequence": "GLSDGEWQQVLNVWGKVEADIAGHGQEVLIRLFTGHPETLEKFDKFKHLKTEAEMKASEDLKKHGTVVLTALGGILKKKGHHEAELKPLAQSHATKHKIPIKYLEFISDAIIHVLHSKHPGDFGADAQGAMTKALELFRNDIAAKYKELGFQG",
            "description": "Human myoglobin - oxygen storage protein in muscle tissue",
            "function": "Oxygen storage",
            "length": 154
        },
        
        "Ubiquitin": {
            "sequence": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
            "description": "Human ubiquitin - protein modification and degradation signal",
            "function": "Protein regulation",
            "length": 76
        },
        
        "Calmodulin": {
            "sequence": "MADQLTEEQIAEFKEAFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVDADGNGTIDFPEFLTMMARKMKDTDSEEEIREAFRVFDKDGNGYISAAELRHVMTNLGEKLTDEEVDEMIREADIDGDGQVNYEEFVQMMTAK",
            "description": "Human calmodulin - calcium-binding messenger protein",
            "function": "Calcium signaling",
            "length": 149
        },
        
        "Cytochrome C": {
            "sequence": "GDVEKGKKIFIMKCSQCHTVEKGGKHKTGPNLHGLFGRKTGQAPGYSYTAANKNKGIIWGEDTLMEYLENPKKYIPGTKMIFVGIKKKEERADLIAYLKKATNE",
            "description": "Human cytochrome c - electron transport chain protein",
            "function": "Electron transport",
            "length": 104
        },
        
        "Thrombin": {
            "sequence": "TFGSGEADCGLRPLFEKKSLEDKTERELLESYIDGRIVEGSDAEIGMSPWQVMLFRKSPQELLCGASLISDRWVLTAAHCLLYPPWDKNFTENDLLVRIGKHSRTRYERNIEKISMLEKIYIHPRYNWRENLDRDIALMKLKKPVAFSDYIHPVCLPDRETAASLLQAGYKGRVTGWGNLKETWTANVGKGQPSVLQVVNLPIVERPVCKDSTRIRITDNMFCAGYKPDEGKRGDACEGDSGGPFVMKSPFNNRWYQMGIVSWGEGCDRDGKYGFYTHVFRLKKWIQKVIDQFGE",
            "description": "Human thrombin - blood coagulation serine protease",
            "function": "Blood clotting",
            "length": 295
        }
    }

def get_motif_examples():
    """Return example protein motifs for analysis"""
    return {
        "Nuclear Localization Signals": {
            "PKKKRKV": "Classical monopartite NLS",
            "KRPAATKKAGQAKKKK": "Bipartite NLS from nucleoplasmin",
            "RKRRQRRR": "HIV Tat NLS"
        },
        
        "Enzyme Active Sites": {
            "GXSXG": "Lipase/esterase consensus",
            "HXXH": "Zinc binding motif",
            "CXXCXXXXHXXXH": "Zinc finger motif",
            "DXDXDGXIXE": "EF-hand calcium binding"
        },
        
        "Protein Interaction Domains": {
            "PXXP": "SH3 domain binding motif",
            "YXXP": "SH2 domain binding motif",
            "RGD": "Integrin binding motif",
            "PDZ": "PDZ domain binding motif"
        },
        
        "Degradation Signals": {
            "PEST": "Protein degradation signal (Pro-Glu-Ser-Thr rich)",
            "KFERQ": "Chaperone-mediated autophagy targeting motif"
        }
    }

def get_training_sequences():
    """Return sequences suitable for model training with labels"""
    training_data = {
        "sequences": [
            # Alpha-helix rich proteins
            "AAEAAAKEAAAKEAAAAKEAAAAKEAAAAKEAA",  # Artificial helix
            "LEELLAKEEAKKEKEALKKEEAEKKEEALKEE",   # Helix-forming sequence
            
            # Beta-sheet rich proteins
            "VYLFKGWYVWFNVYTGWFVGFNVWYVGF",      # Beta-sheet forming
            "VFIYKLWVYFWGVFYWLVYFGWVFYKL",       # Hydrophobic beta strands
            
            # Mixed structures
            "AAEAAAKFIVYWGVKEAALKEAAKFYVWGVKE",  # Mixed helix-sheet
            "GGPGGPGGPKLWVFYGKEAAAKEAAKLWVFYG",  # Flexible linker + structure
            
            # Real protein domains
            "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQCPFDEHVKLVNELTEFAKTCVADESHAGCEK",  # Albumin domain
            "VDNKFNKEQQNAFYEILHLPNLNEEQRNAFIQSLKDDPSQSANLLAEAKKLNDAQAPK",  # Calmodulin domain
        ],
        
        "secondary_structures": [
            # Corresponding structures (H=helix, E=sheet, C=coil)
            list("HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH"),
            list("HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH"),
            list("EEEEEEEEEEEEEEEEEEEEEEEEEEEEE"),
            list("EEEEEEEEEEEEEEEEEEEEEEEEEEEEE"),
            list("HHHHHHHHHHHEEEEEEEEEHHHHHHHHHHHEEEEEEEE"),
            list("CCCCCCCCCCCCEEEEEEEEHHHHHHHHHHHEEEEEEEE"),
            # Real structures would be experimentally determined
            list("CCHHHHHHHHHHHCCCCEEEEEEECCCHHHHHHHHHHHHHCCCEEEEEEECCCHHHHHHHHHHHCCCCEEEEEEECCCCCCCCCC"),
            list("CCHHHHHHHHHHHHCCCEEEEEECCCHHHHHHHHHHHCCCEEEEEECCCCCCCCC"),
        ],
        
        "protein_families": [
            0, 0,  # Structural proteins
            1, 1,  # Membrane proteins
            2, 2,  # Mixed fold
            3,     # Albumin family
            4      # Calcium-binding protein
        ]
    }
    
    return training_data

def get_binding_examples():
    """Return example protein-ligand pairs for binding analysis"""
    return {
        "protein_ligand_pairs": [
            {
                "protein": "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQYLQQCPFDEHVKLVNELTEFAKTCVADESHAGCEK",
                "ligand": "CCO",  # Ethanol
                "description": "Albumin-ethanol interaction",
                "expected_affinity": -2.5
            },
            {
                "protein": "VDNKFNKEQQNAFYEILHLPNLNEEQRNAFIQSLKDDPSQSANLLAEAKKLNDAQAPK",
                "ligand": "[Ca+2]",  # Calcium ion
                "description": "Calmodulin-calcium binding",
                "expected_affinity": -8.0
            },
            {
                "protein": "CPHKFSDKFVWYLFKGWKWKVFFFGWKFVWYLFKGWKWKVFFF",
                "ligand": "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
                "description": "Generic receptor-aspirin interaction",
                "expected_affinity": -4.2
            },
            {
                "protein": "RGDWVKGPKGPLVWYLFKGWDGKDKGKGDWVKGPKGPL",
                "ligand": "CN1CCN(CC1)C2=C(C=C3C(=C2)N=CN=C3NC4=CC(=C(C=C4)F)Cl)OC",  # Drug-like molecule
                "description": "Receptor-drug interaction",
                "expected_affinity": -6.8
            }
        ]
    }

def get_benchmark_datasets():
    """Return information about benchmark datasets"""
    return {
        "CB513": {
            "description": "Benchmark dataset for secondary structure prediction",
            "size": "513 protein chains",
            "resolution": "< 2.5 Å",
            "sequence_identity": "< 25%",
            "structures": ["H", "E", "C"],
            "url": "https://www.princeton.edu/~jzthree/datasets/ICML2014/"
        },
        
        "BindingDB": {
            "description": "Database of protein-ligand binding affinities",
            "size": "> 2.3 million binding data",
            "targets": "> 8,000 protein targets",
            "ligands": "> 800,000 small molecules",
            "url": "https://www.bindingdb.org/"
        },
        
        "SCOPe": {
            "description": "Structural Classification of Proteins",
            "classes": ["All alpha", "All beta", "Alpha/beta", "Alpha+beta"],
            "families": "> 1,000 families",
            "url": "https://scop.berkeley.edu/"
        },
        
        "ChEMBL": {
            "description": "Database of bioactive molecules",
            "compounds": "> 2 million compounds",
            "bioactivities": "> 19 million activities",
            "targets": "> 14,000 targets",
            "url": "https://www.ebi.ac.uk/chembl/"
        }
    }
