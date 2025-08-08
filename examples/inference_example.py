#!/usr/bin/env python3
"""
TICI AI Engine - Inference Example
=================================

Example script demonstrating how to use the trained TICI classification model
for inference on new DSA images.

Usage:
    python inference_example.py --model /path/to/model.pth --input /path/to/dicom
"""

import argparse
import os
import sys
import torch
import json

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from inference import TICIPredictor, load_predictor


def main():
    parser = argparse.ArgumentParser(description='TICI AI Engine Inference')
    
    # Model arguments
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    
    # Input arguments
    parser.add_argument('--input', type=str, required=True,
                       help='Path to DICOM file or directory')
    parser.add_argument('--batch', type=str, nargs='+', default=None,
                       help='Multiple DICOM paths for batch processing')
    
    # Output arguments
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for results')
    parser.add_argument('--save_visualization', action='store_true',
                       help='Save prediction visualization')
    parser.add_argument('--save_report', action='store_true',
                       help='Save comprehensive assessment report')
    parser.add_argument('--analyze_dynamics', action='store_true',
                       help='Analyze and save contrast dynamics')
    
    # Hardware arguments
    parser.add_argument('--device', type=str, default='auto',
                       choices=['auto', 'cuda', 'cpu'],
                       help='Device to use for inference')
    
    # Display arguments
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed results')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress output except results')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    if not args.quiet:
        print("TICI AI Engine Inference")
        print("=" * 50)
        print(f"Model: {args.model}")
        print(f"Device: {device}")
        print()
    
    # Validate inputs
    if not os.path.exists(args.model):
        raise ValueError(f"Model file does not exist: {args.model}")
    
    if not os.path.exists(args.input):
        raise ValueError(f"Input path does not exist: {args.input}")
    
    # Create output directory if specified
    if args.output:
        os.makedirs(args.output, exist_ok=True)
    
    try:
        # Load predictor
        if not args.quiet:
            print("Loading model...")
        
        predictor = load_predictor(args.model, device)
        
        if not args.quiet:
            print("Model loaded successfully!")
            print()
        
        # Process input(s)
        if args.batch:
            # Batch processing
            if not args.quiet:
                print(f"Processing {len(args.batch)} DICOM sequences...")
            
            results = predictor.predict_batch(args.batch)
            
            # Save batch results
            if args.output:
                batch_results_path = os.path.join(args.output, 'batch_results.json')
                with open(batch_results_path, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"Batch results saved to: {batch_results_path}")
            
            # Print summary
            successful = sum(1 for r in results if 'error' not in r)
            print(f"\\nBatch processing completed: {successful}/{len(results)} successful")
            
            for i, result in enumerate(results):
                if 'error' not in result:
                    print(f"{i+1}. {os.path.basename(result['dicom_path'])}: "
                          f"{result['predicted_tici_grade']} (confidence: {result['confidence']:.3f})")
                else:
                    print(f"{i+1}. {os.path.basename(result['dicom_path'])}: ERROR - {result['error']}")
        
        else:
            # Single prediction
            if not args.quiet:
                print(f"Processing: {args.input}")
                print()
            
            # Make prediction
            results = predictor.predict(args.input, return_features=True, return_territory_map=True)
            
            # Print results
            print("TICI Assessment Results")
            print("-" * 30)
            print(f"Predicted TICI Grade: {results['predicted_tici_grade']}")
            print(f"Confidence: {results['confidence']:.3f}")
            print(f"Description: {results['description']}")
            
            if args.verbose:
                print("\\nClass Probabilities:")
                for grade, prob in results['class_probabilities'].items():
                    print(f"  {grade}: {prob:.3f}")
            
            # Save visualization
            if args.save_visualization:
                if args.output:
                    viz_path = os.path.join(args.output, 'prediction_visualization.png')
                else:
                    viz_path = 'prediction_visualization.png'
                
                predictor.visualize_prediction(args.input, viz_path)
                print(f"\\nVisualization saved to: {viz_path}")
            
            # Save comprehensive report
            if args.save_report:
                if args.output:
                    report_path = os.path.join(args.output, 'assessment_report.json')
                else:
                    report_path = 'assessment_report.json'
                
                report = predictor.generate_report(args.input, report_path)
                print(f"\\nComprehensive report saved to: {report_path}")
            
            # Analyze contrast dynamics
            if args.analyze_dynamics:
                if args.output:
                    dynamics_path = os.path.join(args.output, 'contrast_dynamics.png')
                else:
                    dynamics_path = 'contrast_dynamics.png'
                
                dynamics = predictor.analyze_contrast_dynamics(args.input, dynamics_path)
                print(f"\\nContrast dynamics analysis saved to: {dynamics_path}")
            
            # Save results JSON
            if args.output:
                results_path = os.path.join(args.output, 'prediction_results.json')
                # Remove numpy arrays for JSON serialization
                json_results = {k: v for k, v in results.items() 
                              if k not in ['features', 'territory_map']}
                with open(results_path, 'w') as f:
                    json.dump(json_results, f, indent=2)
                print(f"\\nResults saved to: {results_path}")
        
    except Exception as e:
        print(f"Inference failed with error: {e}")
        raise


if __name__ == "__main__":
    main()

