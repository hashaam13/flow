import torch
import numpy as np
import pandas as pd
from typing import Union, Tuple
from selene_sdk.utils import NonStrandSpecific
from utils.sei import Sei
from utils.esm import upgrade_state_dict
import argparse

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

def load_sei_model(model_path: str = 'data/promoter_design/best.sei.model.pth.tar',
                   features_path: str = 'data/promoter_design/target.sei.names'):
    """
    Load the SEI model and feature names.
    
    Args:
        model_path: Path to SEI model weights
        features_path: Path to SEI feature names file
    
    Returns:
        sei_model: Loaded SEI model
        seifeatures: DataFrame with feature names
        h3k4me3_idx: Boolean index for H3K4me3 features
    """
    # Load feature names
    seifeatures = pd.read_csv(features_path, sep='|', header=None)
    
    # Load SEI model
    sei = NonStrandSpecific(Sei(4096, 21907))
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    sei.load_state_dict(
        upgrade_state_dict(
            ckpt["state_dict"],
            prefixes=["module."],
        )
    )
    sei.to(device)
    sei.eval()
    
    # Get H3K4me3 index
    h3k4me3_idx = seifeatures[1].str.strip().values == 'H3K4me3'
    
    return sei, seifeatures, h3k4me3_idx


def get_sei_profile(seq_one_hot: torch.Tensor, 
                    sei: NonStrandSpecific,
                    device: str = device) -> np.ndarray:
    """
    Get SEI predictions for one-hot encoded sequences.
    
    Args:
        seq_one_hot: One-hot encoded sequences [batch, length, 4]
        sei: SEI model
        device: Computing device
    
    Returns:
        SEI predictions [batch, 21907]
    """
    B, L, K = seq_one_hot.shape
    sei_inp = torch.cat([torch.ones((B, 4, 1536), device=device) * 0.25,
                         seq_one_hot.transpose(1, 2),
                         torch.ones((B, 4, 1536), device=device) * 0.25], 2)  # batchsize x 4 x 4,096
    
    with torch.no_grad():
        sei_out = sei(sei_inp).cpu().detach().numpy()  # batchsize x 21,907
    
    return sei_out


def predict_h3k4me3_scores(sequences: Union[str, np.ndarray],
                           batch_size: int = 128,
                           model_path: str = 'data/promoter_design/best.sei.model.pth.tar',
                           features_path: str = 'data/promoter_design/target.sei.names',
                           return_indices: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Predict H3K4me3 scores for input sequences and return in descending order.
    
    Args:
        sequences: Path to .npy file or numpy array of shape [batch, length]
        batch_size: Batch size for processing
        model_path: Path to SEI model weights
        features_path: Path to SEI feature names file
        return_indices: If True, also return the original indices sorted by score
    
    Returns:
        If return_indices=False: sorted_scores (descending order)
        If return_indices=True: (sorted_scores, sorted_indices)
    """
    # Load sequences if path is provided
    if isinstance(sequences, str):
        sequences = np.load(sequences)
    
    # Validate input shape
    if len(sequences.shape) != 2:
        raise ValueError(f"Expected sequences of shape [batch, length], got {sequences.shape}")
    
    num_seqs, seq_len = sequences.shape
    print(f"Processing {num_seqs} sequences of length {seq_len}")
    
    # Load SEI model
    sei, seifeatures, h3k4me3_idx = load_sei_model(model_path, features_path)
    
    # Initialize predictions array
    all_predictions = np.zeros((num_seqs, 21907))
    
    # Process sequences in batches
    with torch.no_grad():
        for i in range(0, num_seqs, batch_size):
            batch = sequences[i:i+batch_size]
            
            # Convert to tensor and one-hot encode
            batch_tensor = torch.LongTensor(batch).to(device)
            seq_one_hot = torch.nn.functional.one_hot(batch_tensor, num_classes=4).float()
            
            # Get SEI predictions
            sei_out = get_sei_profile(seq_one_hot, sei, device)
            all_predictions[i:i+batch_size] = sei_out
            
            if (i + batch_size) % (batch_size * 10) == 0 or i + batch_size >= num_seqs:
                print(f"Processed {min(i + batch_size, num_seqs)}/{num_seqs} sequences")
    
    # Calculate H3K4me3 mean scores
    h3k4me3_scores = all_predictions[:, h3k4me3_idx].mean(axis=1)  # [num_seqs]
    
    # Sort in descending order
    sorted_indices = np.argsort(h3k4me3_scores)[::-1]  # Descending order
    sorted_scores = h3k4me3_scores[sorted_indices]
    
    if return_indices:
        return sorted_scores, sorted_indices
    else:
        return sorted_scores


def main():
    """
    Main function to run from command line.
    """
    parser = argparse.ArgumentParser(description='Predict H3K4me3 scores for promoter sequences')
    parser.add_argument('--input_file', type=str, default='/home/hmuhammad/flow/random_dna_sequences_7497.npy', 
                       help='Path to .npy file containing sequences of shape [batch, length]')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for processing (default: 128)')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Path to save sorted scores (optional)')
    parser.add_argument('--model_path', type=str, default='data/promoter_design/best.sei.model.pth.tar',
                       help='Path to SEI model weights')
    parser.add_argument('--features_path', type=str, default='data/promoter_design/target.sei.names',
                       help='Path to SEI feature names file')
    parser.add_argument('--return_indices', action='store_true',
                       help='Also save the sorted indices')
    
    args = parser.parse_args()
    
    # Predict scores
    result = predict_h3k4me3_scores(
        sequences=args.input_file,
        batch_size=args.batch_size,
        model_path=args.model_path,
        features_path=args.features_path,
        return_indices=True  # Always get indices for saving
    )
    
    sorted_scores, sorted_indices = result
    
    # Print summary statistics
    print("\n" + "="*50)
    print("H3K4me3 Prediction Summary")
    print("="*50)
    print(f"Number of sequences: {len(sorted_scores)}")
    print(f"Score range: [{sorted_scores.min():.4f}, {sorted_scores.max():.4f}]")
    print(f"Mean score: {sorted_scores.mean():.4f}")
    print(f"Std score: {sorted_scores.std():.4f}")
    print(f"\nTop 10 scores:")
    for i, score in enumerate(sorted_scores[:10]):
        print(f"  Rank {i+1}: {score:.6f} (original index: {sorted_indices[i]})")

    np.save("random_7497_sorted_scores.npy", sorted_scores)
    
    # Save results if output file is specified
    if args.output_file:
        save_dict = {
            'sorted_scores': sorted_scores,
            'sorted_indices': sorted_indices if args.return_indices else None
        }
        np.savez(args.output_file, **save_dict)
        print(f"\nResults saved to {args.output_file}")
        
        # Also save as CSV for easy viewing
        csv_filename = args.output_file.replace('.npz', '.csv')
        df = pd.DataFrame({
            'rank': range(1, len(sorted_scores) + 1),
            'original_index': sorted_indices,
            'h3k4me3_score': sorted_scores
        })
        df.to_csv(csv_filename, index=False)
        print(f"Results also saved as CSV to {csv_filename}")
    
    return sorted_scores, sorted_indices

if __name__ == "__main__":
    main()