import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
import numpy as np
import h5py
import joblib
import os 
import glob 

#VAE
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=10):
        super(VAE, self).__init__()
        # Encoder layers
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_log_var = nn.Linear(128, latent_dim)

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim, 128)
        self.fc4 = nn.Linear(128, 256)
        self.fc5 = nn.Linear(256, input_dim)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc_mu(h), self.fc_log_var(h)

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc3(z))
        h = F.relu(self.fc4(h))
        return self.fc5(h)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        reconstruction = self.decode(z)
        return reconstruction, mu, log_var, z

#push encodings and pull them based on similarity
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2)
        loss_contrastive = torch.mean(
            (1 - label) * torch.pow(euclidean_distance, 2) +
            (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )
        return loss_contrastive

#creates training pairs to look at data 
class SiameseGestureDataset(Dataset):
    def __init__(self, features, gesture_labels, position_labels):
        self.features = features
        self.gesture_labels = gesture_labels
        self.position_labels = position_labels
        self.unique_gestures = np.unique(gesture_labels)
        self.gesture_to_indices = {g: np.where(gesture_labels == g)[0] for g in self.unique_gestures}

    def __getitem__(self, index):
        anchor_features = self.features[index]
        anchor_gesture = self.gesture_labels[index]
        anchor_position = self.position_labels[index]
        
        should_get_same_gesture = np.random.randint(0, 2)
        if should_get_same_gesture:
            possible_indices = self.gesture_to_indices[anchor_gesture]
            different_pos_indices = [i for i in possible_indices if self.position_labels[i] != anchor_position]
            pair_index = np.random.choice(different_pos_indices if len(different_pos_indices) > 0 else possible_indices)
            label = 0 # 0 indicates the pair is "similar".
        else:
            different_gestures = np.random.choice(list(set(self.unique_gestures) - {anchor_gesture}))
            pair_index = np.random.choice(self.gesture_to_indices[different_gestures])
            label = 1 # 1 indicates the pair is "different".

        pair_features = self.features[pair_index]
        return (torch.tensor(anchor_features, dtype=torch.float),
                torch.tensor(pair_features, dtype=torch.float),
                torch.tensor(label, dtype=torch.float))

    def __len__(self):
        return len(self.features)


# takes a matrix and converts it to a vector
def extract_features(signal_matrix):
    mean_features = np.mean(signal_matrix, axis=1)
    std_features = np.std(signal_matrix, axis=1)
    return np.concatenate([mean_features, std_features])


# finds all data files and processes them 
def load_and_process_folder(folder_path):
    print(f"--- Processing all data in folder: {folder_path} ---")
    
    csv_files = glob.glob(os.path.join(folder_path, '*_trials.csv'))
    
    if not csv_files:
        print(f"Error: No '*_trials.csv' files found in '{folder_path}'")
        return None

    all_dataframes = []
    for csv_file in csv_files:
        print(f"  - Loading file triplet for: {os.path.basename(csv_file)}")
        base_name = os.path.basename(csv_file).replace('_trials.csv', '')
        
        emg_file_path = os.path.join(folder_path, f"{base_name}_emg_data.hdf5")
        glove_file_path = os.path.join(folder_path, f"{base_name}_glove_data.hdf5")
       
        try:
            labels_df = pd.read_csv(csv_file)
        except FileNotFoundError:
            print(f"    - Skipping: Could not find CSV file {csv_file}")
            continue

        all_features = []
        try:
            with h5py.File(emg_file_path, 'r') as emg_file, \
                 h5py.File(glove_file_path, 'r') as glove_file:
                for trial_num in labels_df['trial_no']:
                    trial_key = str(trial_num)
                    emg_matrix = emg_file[trial_key][:]
                    emg_features = extract_features(emg_matrix)
                    glove_matrix = glove_file[trial_key][:]
                    glove_features = extract_features(glove_matrix)
                    combined_trial_features = np.concatenate([emg_features, glove_features])
                    all_features.append(combined_trial_features)
        except (FileNotFoundError, KeyError) as e:
            print(f"    - Skipping {base_name}: Error loading HDF5 data ({e}). Make sure EMG and Glove files exist.")
            continue
        
        features_df = pd.DataFrame(all_features)
        features_df.columns = features_df.columns.astype(str)
        df_single_file = pd.concat([labels_df, features_df], axis=1)
        all_dataframes.append(df_single_file)
    
    if not all_dataframes:
        print("Error: No data was successfully loaded.")
        return None
    
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"Finished processing folder. Final combined shape: {combined_df.shape}")
    return combined_df


if __name__ == '__main__':
 
    # paths
    TRAIN_DATA_FOLDER = 'data/train'
    TEST_DATA_FOLDER = 'data/test'
    GESTURE_COLUMN = 'grasp'
    POSITION_COLUMN = 'target_position'
    
    # load and process datasets 
    train_df = load_and_process_folder(TRAIN_DATA_FOLDER)
    test_df = load_and_process_folder(TEST_DATA_FOLDER)

    if train_df is None or test_df is None:
        print("\nExiting due to data loading errors.")
        exit()
    
    # prepare data for model
    print("\n--- Preprocessing Data ---")
    label_cols = ['row_number', 'target_position', 'grasp', 'trial_no', 'block']
    feature_columns = [col for col in train_df.columns if col not in label_cols]
    
    scaler = StandardScaler()
    gesture_encoder = LabelEncoder()
    position_encoder = LabelEncoder()
    
    
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])
    print("Scaler fitted on training data.")
    
    
    all_gestures = pd.concat([train_df[GESTURE_COLUMN], test_df[GESTURE_COLUMN]], ignore_index=True)
    all_positions = pd.concat([train_df[POSITION_COLUMN], test_df[POSITION_COLUMN]], ignore_index=True)
    gesture_encoder.fit(all_gestures)
    position_encoder.fit(all_positions)
    print("Label encoders fitted on all possible labels from train and test data.")

    # transform datasets
    train_df[GESTURE_COLUMN] = gesture_encoder.transform(train_df[GESTURE_COLUMN])
    train_df[POSITION_COLUMN] = position_encoder.transform(train_df[POSITION_COLUMN])
    test_df[feature_columns] = scaler.transform(test_df[feature_columns])
    test_df[GESTURE_COLUMN] = gesture_encoder.transform(test_df[GESTURE_COLUMN])
    test_df[POSITION_COLUMN] = position_encoder.transform(test_df[POSITION_COLUMN])
    print("Training and testing data have been transformed.")
    
    # data into x and y
    X_train = train_df[feature_columns].values
    y_gesture_train = train_df[GESTURE_COLUMN].values
    y_position_train = train_df[POSITION_COLUMN].values
    X_test = test_df[feature_columns].values
    y_gesture_test = test_df[GESTURE_COLUMN].values

    # VAE training
    print("\n--- Training the Model ---")
    train_dataset = SiameseGestureDataset(X_train, y_gesture_train, y_position_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    input_dim = len(feature_columns)
    model = VAE(input_dim=input_dim, latent_dim=2)
    contrastive_loss_fn = ContrastiveLoss()
    reconstruction_loss_fn = nn.MSELoss(reduction='sum')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # training loop
    num_epochs = 50
    for epoch in range(num_epochs):
        for data1, data2, label in train_loader:
            recon1, mu1, log_var1, z1 = model(data1)
            recon2, mu2, log_var2, z2 = model(data2)
            
            contrastive_loss = contrastive_loss_fn(z1, z2, label)
            recon_loss1 = reconstruction_loss_fn(recon1, data1)
            recon_loss2 = reconstruction_loss_fn(recon2, data2)
            kl_div1 = -0.5 * torch.sum(1 + log_var1 - mu1.pow(2) - log_var1.exp())
            kl_div2 = -0.5 * torch.sum(1 + log_var2 - mu2.pow(2) - log_var2.exp())
            vae_loss = recon_loss1 + recon_loss2 + kl_div1 + kl_div2
            
            total_loss = contrastive_loss + 0.0001 * vae_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss.item():.4f}')
    print("Training finished.")

    
    print("\n--- Saving model and scaler ---")
    torch.save(model.state_dict(), 'vae_model.pth')
    joblib.dump(scaler, 'data_scaler.gz')
    joblib.dump(gesture_encoder, 'gesture_encoder.gz') 
    print("Model and scalers saved.")

    # generating encodings
    print("\n--- Generating Encodings for the Unseen Test Set ---")
    model.eval()
    with torch.no_grad():
        test_data_tensor = torch.tensor(X_test, dtype=torch.float)
        _, test_encodings, _, _ = model(test_data_tensor)
        test_encodings = test_encodings.numpy()
        print(f"Successfully generated {test_encodings.shape[0]} encodings for the test set.")
        
        # printing encodings
        print("\n--- All Generated Test Encodings ---")
        for i in range(len(test_encodings)):
            encoding = test_encodings[i]
            # original gesture
            original_label = gesture_encoder.inverse_transform([y_gesture_test[i]])[0]
            print(f"Sample {i+1}: Encoding = {encoding}, Original Grasp = '{original_label}'")
       

