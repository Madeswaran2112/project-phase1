import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import glob

# 1. Load the exact same dataset subset as Random Forest
all_csvs = glob.glob("**/*.csv", recursive=True)
data_csvs = [f for f in all_csvs if "Features" not in f]
target_csv = data_csvs[0]

print(f"==> Loading dataset for Edge-Level GCN: {target_csv}")
df = pd.read_csv(target_csv, nrows=100000) # Using 10,0000 rows for balanced graph training

# 2. Map columns dynamicall
src_col = 'IPV4_SRC_ADDR' if 'IPV4_SRC_ADDR' in df.columns else df.columns[0]
dst_col = 'IPV4_DST_ADDR' if 'IPV4_DST_ADDR' in df.columns else df.columns[1]
label_col = next((c for c in df.columns if c.lower() in ['label', 'attack', 'class']), df.columns[-1])

# 3. Map IP addresses to unique integer node indices
unique_ips = pd.unique(df[[src_col, dst_col]].values.ravel())
ip_to_idx = {ip: idx for idx, ip in enumerate(unique_ips)}

src_indices = df[src_col].map(ip_to_idx).values
dst_indices = df[dst_col].map(ip_to_idx).values
edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)

# 4. Extract numerical edge features (packets, bytes, etc.)
exclude_cols = [src_col, dst_col, label_col]
num_cols = [c for c in df.select_dtypes(include=['number']).columns if c not in exclude_cols]
feature_cols = num_cols[:4]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[feature_cols].fillna(0).values)
edge_attr = torch.tensor(scaled_features, dtype=torch.float)

# Edge labels (0 = Benign, 1 = Attack)
edge_labels = torch.tensor(df[label_col].values, dtype=torch.long)

# 5. Setup Node Features (Identity matrix or degree-based features)
num_nodes = len(unique_ips)
x = torch.eye(num_nodes, dtype=torch.float)

# Create PyTorch Geometric Data Object
graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=edge_labels)
print(f"Graph Built | Nodes: {graph_data.num_nodes}, Edges (Flows): {graph_data.num_edges}")

# 6. Define Edge-Classification GCN Architecture
class EdgeGCN(nn.Module):
    def __init__(self, num_node_features, hidden_dim, num_edge_features):
        super(EdgeGCN, self).__init__()
        self.conv1 = GCNConv(num_node_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        # Edge classifier combines source node embedding, dest node embedding, and edge attributes
        self.edge_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_edge_features, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2) # Binary classification: Benign vs Attack
        )

    def forward(self, x, edge_index, edge_attr):
        # Step 1: Learn structural node embeddings via GCN convolutions
        z = self.conv1(x, edge_index)
        z = F.relu(z)
        z = F.dropout(z, training=self.training, p=0.3)
        z = self.conv2(z, edge_index)
        
        # Step 2: Extract source and destination node representations for each edge
        row, col = edge_index # row = source node, col = destination node
        z_src = z[row]
        z_dst = z[col]
        
        # Step 3: Concatenate node embeddings with the raw edge attributes
        edge_representations = torch.cat([z_src, z_dst, edge_attr], dim=-1)
        
        # Step 4: Classify each edge
        out = self.edge_classifier(edge_representations)
        return F.log_softmax(out, dim=1)

# Instantiate model
model = EdgeGCN(num_node_features=graph_data.num_nodes, hidden_dim=32, num_edge_features=edge_attr.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = nn.NLLLoss()

# 7. Training Loop (80% Train, 20% Train/Test split mask can be applied, or train on full graph for baseline comparison)
print("\n==> Starting Edge-Level GCN Training...")
model.train()
for epoch in range(100):
    optimizer.zero_grad()
    out = model(graph_data.x, graph_data.edge_index, graph_data.edge_attr)
    loss = criterion(out, graph_data.y)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f}")

# 8. Evaluation on Edges (Flow-level)
model.eval()
with torch.no_grad():
    out = model(graph_data.x, graph_data.edge_index, graph_data.edge_attr)
    pred = out.argmax(dim=1)
    
    y_true = graph_data.y.cpu().numpy()
    y_pred = pred.cpu().numpy()
    gcn_acc = accuracy_score(y_true, y_pred)
    
    print("\n" + "="*45)
    print(" EDGE-LEVEL GCN EVALUATION RESULTS")
    print("="*45)
    print(classification_report(y_true, y_pred, target_names=['Benign', 'Malicious/Attack']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print(f"\nEdge-Level GCN Accuracy: {gcn_acc * 100:.2f}%")