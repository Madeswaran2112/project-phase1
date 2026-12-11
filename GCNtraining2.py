import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.preprocessing import StandardScaler
import pandas as pd
import glob
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# 1. Automatically locate the CSV file
csv_files = glob.glob("**/*.csv", recursive=True)
csv_files = [f for f in csv_files if "Features" not in f]
target_csv = csv_files[0]
print(f"==> Loading data from: {target_csv}")

# Load a manageable subset (50,000 rows) to prevent RAM overload
df = pd.read_csv(target_csv, nrows=50000)

# 2. Identify column names dynamically
cols = [c.lower() for c in df.columns]
src_col = next((df.columns[i] for i, c in enumerate(cols) if 'src' in c and 'ip' in c), df.columns[0])
dst_col = next((df.columns[i] for i, c in enumerate(cols) if 'dst' in c and 'ip' in c), df.columns[1])
label_col = next((c for c in df.columns if 'label' in c.lower() or 'attack' in c.lower() or 'class' in c.lower()), df.columns[-1])

print(f"Using Source IP column: '{src_col}'")
print(f"Using Destination IP column: '{dst_col}'")
print(f"Using Label column: '{label_col}'")

# 3. Map IP addresses to unique integer node indices
unique_ips = pd.unique(df[[src_col, dst_col]].values.ravel())
ip_to_idx = {ip: idx for idx, ip in enumerate(unique_ips)}

src_indices = df[src_col].map(ip_to_idx).values
dst_indices = df[dst_col].map(ip_to_idx).values
edge_index = torch.tensor(np.array([src_indices, dst_indices]), dtype=torch.long)

# 4. Extract numerical edge features (packets, bytes, etc.)
num_cols = df.select_dtypes(include=['number']).columns.tolist()
if label_col in num_cols:
    num_cols.remove(label_col)
feature_cols = num_cols[:3] # Pick first 3 numerical features

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[feature_cols].fillna(0).values)
edge_attr = torch.tensor(scaled_features, dtype=torch.float)

# 5. Setup Node Features and Target Labels
num_nodes = len(unique_ips)
x = torch.eye(num_nodes, dtype=torch.float) # Identity matrix for node features

node_labels = torch.zeros(num_nodes, dtype=torch.long)
for _, row in df.iterrows():
    if row[label_col] == 1: # 1 = Malicious / Lateral Movement
        src_idx = ip_to_idx.get(row[src_col])
        if src_idx is not None:
            node_labels[src_idx] = 1

# Create PyTorch Geometric Data Object
graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=node_labels)
print(f"\nGraph Built Successfully! Nodes: {graph_data.num_nodes}, Edges: {graph_data.num_edges}")

# 6. Define the GCN Model Architecture
class NetFlowGCN(nn.Module):
    def __init__(self, num_features, hidden_dim, num_classes):
        super(NetFlowGCN, self).__init__()
        self.conv1 = GCNConv(num_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training, p=0.5)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

model = NetFlowGCN(num_features=graph_data.num_num_node_features if hasattr(graph_data, 'num_num_node_features') else graph_data.num_nodes, 
                   hidden_dim=32, num_classes=2)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
criterion = nn.NLLLoss()

# 7. Training Loop
print("\n==> Starting GCN Training...")
model.train()
for epoch in range(100):
    optimizer.zero_grad()
    out = model(graph_data.x, graph_data.edge_index)
    loss = criterion(out, graph_data.y)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f}")

# 8. Evaluation
model.eval()
with torch.no_grad():
    out = model(graph_data.x, graph_data.edge_index)
    pred = out.argmax(dim=1)
    
    # Convert PyTorch tensors to NumPy for sklearn metrics
    y_true = graph_data.y.cpu().numpy()
    y_pred = pred.cpu().numpy()
    
    print("\n" + "="*40)
    print(" RESEARCH EVALUATION METRICS")
    print("="*40)
    print(classification_report(y_true, y_pred, target_names=['Benign', 'Malicious/Attack']))
    
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)