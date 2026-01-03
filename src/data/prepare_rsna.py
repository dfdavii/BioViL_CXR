def prepare_rsna_labels_only(base_dir="/media/dfdavii/0ec6eb10-644f-4b9d-bc0c-8fbc6af8fd57/BioViL_CXR/data/rsna_pneumonia/"):
    """
    Prepare RSNA labels without converting DICOM files
    Much faster and saves disk space!
    """
    import pandas as pd
    import json
    from pathlib import Path
    from sklearn.model_selection import train_test_split
    
    base_path = Path(base_dir)
    raw_dir = base_path / 'raw/rsna-pneumonia-detection-challenge/'
    processed_dir = base_path / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("RSNA Pneumonia - Label Preparation (No DICOM Conversion)")
    print("="*60)
    
    # Load labels
    labels_file = raw_dir / 'stage_2_train_labels.csv'
    if not labels_file.exists():
        print(f"❌ Labels file not found: {labels_file}")
        print("Please download RSNA dataset first:")
        print("  kaggle competitions download -c rsna-pneumonia-detection-challenge")
        return False
    
    labels_df = pd.read_csv(labels_file)
    
    # Load detailed class info
    detail_file = raw_dir / 'stage_2_detailed_class_info.csv'
    if detail_file.exists():
        detail_df = pd.read_csv(detail_file)
    else:
        detail_df = labels_df.groupby('patientId')['Target'].max().reset_index()
        detail_df.columns = ['patientId', 'class']
        detail_df['class'] = detail_df['class'].map({0: 'Normal', 1: 'Lung Opacity'})
    
    # Create classification labels
    classification_data = []
    for _, row in detail_df.iterrows():
        patient_id = row['patientId']
        label = 0 if row.get('class') == 'Normal' else 1
        
        classification_data.append({
            'patient_id': patient_id,
            'label': label,
            'class_name': 'Normal' if label == 0 else 'Pneumonia'
        })
    
    class_df = pd.DataFrame(classification_data)
    
    print(f"\n📊 Dataset Statistics:")
    print(f"Total: {len(class_df)}")
    print(f"Normal: {(class_df['label'] == 0).sum()}")
    print(f"Pneumonia: {(class_df['label'] == 1).sum()}")
    
    # Split
    train_val_df, test_df = train_test_split(
        class_df, test_size=0.2, random_state=42, stratify=class_df['label']
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, random_state=42, stratify=train_val_df['label']
    )
    
    # Save
    train_df.to_csv(processed_dir / 'train.csv', index=False)
    val_df.to_csv(processed_dir / 'val.csv', index=False)
    test_df.to_csv(processed_dir / 'test.csv', index=False)
    
    print(f"\nSplits:")
    print(f"Train: {len(train_df)}")
    print(f"Val: {len(val_df)}")
    print(f"Test: {len(test_df)}")
    
    # Phrase grounding
    bbox_df = labels_df[labels_df['Target'] == 1].copy()
    if not bbox_df.empty:
        grounding_data = []
        for _, row in bbox_df.iterrows():
            grounding_data.append({
                'patient_id': row['patientId'],
                'phrase': 'pneumonia opacity in the lung',
                'bbox_x_min': row['x'] / 1024,
                'bbox_y_min': row['y'] / 1024,
                'bbox_x_max': (row['x'] + row['width']) / 1024,
                'bbox_y_max': (row['y'] + row['height']) / 1024,
            })
        
        grounding_df = pd.DataFrame(grounding_data)
        grounding_df.to_csv(processed_dir / 'phrase_grounding.csv', index=False)
        print(f"✅ Created {len(grounding_df)} phrase grounding annotations")
    
    print("\n✅ Label preparation complete!")
    print(f"Files saved to: {processed_dir}")
    print("\nDICOM files remain in: {raw_dir}/stage_2_train_images/")
    print("Dataset will load them directly - no conversion needed!")
    
    return True


if __name__ == '__main__':
    # Example usage
    prepare_rsna_labels_only()
