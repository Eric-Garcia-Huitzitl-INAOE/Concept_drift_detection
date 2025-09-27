# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 12:28:30 2025

@author: Eric_
"""
import time
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.cluster import DBSCAN

import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
import time

df_loaded = pd.read_csv("combined_windows_40.csv")
x_train_loaded = df_loaded.drop("label", axis=1).to_numpy()
y_train_loaded = df_loaded["label"].to_numpy()


#scaler = StandardScaler()
#act_sliding = scaler.fit_transform(x_train_loaded)
#act_sliding[np.isnan(act_sliding)] = 0
#x_train_loaded=act_sliding

print("Cargado")


window_size = 1000
# Número de ventanas completas
num_windows = len(x_train_loaded) // window_size

# Crear listas de ventanas
x_windows = [x_train_loaded[i*window_size:(i+1)*window_size] for i in range(num_windows)]
y_windows = [y_train_loaded[i*window_size:(i+1)*window_size] for i in range(num_windows)]



# Opcional: si sobra un resto, lo puedes agregar como última ventana
if len(x_train_loaded) % window_size != 0:
    x_windows.append(x_train_loaded[num_windows*window_size:])
    y_windows.append(y_train_loaded[num_windows*window_size:])

print(f"Se crearon {len(x_windows)} ventanas de tamaño ~{window_size}")
print("Tamaño de la primera ventana:", x_windows[0].shape)


indices = []
rho_values = []


# Parámetro de suavizado (0 < alpha ≤ 1)
alpha = 0.3  

rho_values = []
ewma_values = []   # aquí guardamos los valores suavizados
indices = []

# Inicializamos EWMA con el primer valor que aparezca
ewma_prev = None  
pca = PCA(n_components=2)
ven_ref = pca.fit_transform(x_windows[0])


# Para cada ventana siguiente

prom_detection =[]

#Aqui vamos a medir el tiempo que le tarda detectar un drift en una ventna
for i in range(num_windows):
    inicio = time.time()
    ven_t_x = pca.transform(x_windows[i])  # no usar fit_transform aquí
    spearman_coef_ven_t_x = spearmanr(ven_t_x[:, 1], ven_t_x[:, 0])
    fin = time.time()
    rho = spearman_coef_ven_t_x[0]
    execution_time = (fin - inicio) * 1000
    prom_detection.append(execution_time)
    rho_values.append(rho)
    indices.append(rho)
    
 
   
    
    
rf_model = DecisionTreeClassifier(criterion="gini", max_depth=100, random_state=42)

rf_model.fit(x_windows[0], y_windows[0])

#rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
#rf_model.fit(x_windows[0], y_windows[0])

# Lista para almacenar la precisión por ventana
false_alarm_rates = []
delta=[]
f1_scores = []
precisions = []
accuracies = []
delta = []

for i in range(num_windows):
    y_pred = rf_model.predict(x_windows[i])
    acc = accuracy_score(y_windows[i], y_pred)
    accuracies.append(acc)
    delta_val = rho_values[i] - rho_values[0]
    delta.append(delta_val)
    print(f"Sliding Window: {i} -- rho_values: {rho_values[i]:.4f} Accuracy: {acc:.4f} Delta: {delta_val:.4f}")
#print("Promedio = ",np.mean(precisions))
print("Desviacion estandar: ",np.std(delta))

count = sum(1 for acc in accuracies if 0.9 < acc < 0.997)

print("Cantidad de graduales", count)


count_2 = sum(1 for acc in accuracies if  0 < acc < 0.9)

print("Cantidad de abruptos", count_2)

print("Precision Media: ",np.mean(accuracies))

print("Media de deteccion: ", np.mean(prom_detection))

window_to_evaluate = 0
windows_group = 1





#rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
#rf_model.fit(x_windows[0], y_windows[0])

# Entrenamiento
rf_model = DecisionTreeClassifier(criterion="entropy", max_depth=100, random_state=42)
inicio = time.time()
rf_model.fit(x_windows[window_to_evaluate], y_windows[window_to_evaluate])
fin = time.time()
execution_time = (fin - inicio) * 1000
print("Adaptation Time: ",execution_time) 
# Predicción
inicio = time.time()
y_pred = rf_model.predict(x_windows[windows_group])
fin = time.time()
execution_time = (fin - inicio) * 1000
print("Inference Time: ",execution_time) 
# Accuracy
acc = accuracy_score(y_windows[windows_group], y_pred)

# Precision (promedio macro si hay más de 2 clases)
prec = precision_score(y_windows[windows_group], y_pred, average='macro')

# Recall (para detection rate)
dr = recall_score(y_windows[windows_group], y_pred, average='macro')

# F1 score
f1 = f1_score(y_windows[windows_group], y_pred, average='macro')

# False Alarm Rate (FAR) 
# FAR = FP / (FP + TN)
cm = confusion_matrix(y_windows[windows_group], y_pred)
if cm.shape == (2,2):  # binario
    FP = cm[0,1]
    TN = cm[0,0]
    far = FP / (FP + TN)
else:
    # Para multiclass, promedia los falsos positivos por clase
    FP = cm.sum(axis=0) - np.diag(cm)
    TN = cm.sum() - (FP + np.sum(cm, axis=1) - np.diag(cm) + np.diag(cm))
    far = np.mean(FP / (FP + TN))

print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Detection Rate (Recall): {dr:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"False Alarm Rate: {far:.4f}")
print("$sw_",0, "$ & ",prec, " & ",acc, " & ",dr, " & ",far, " & ",f1," & No \ \ ",)
#$SW_0$ & 1.0000 & 1.0000 & 1.0000 & 0.0000 & 1.0000 & No \\

dbscan = DBSCAN(eps=0.009, min_samples=1)  
X = np.array(rho_values)
y_pred_cluster = dbscan.fit_predict(X.reshape(-1,1))

clusters_dict = {}
window_indices = list(range(num_windows))
for idx, label in zip(window_indices, y_pred_cluster):
    clusters_dict.setdefault(label, []).append(idx)
    
for cluster, window_indices in clusters_dict.items():
    # Obtener los rho_values correspondientes a las ventanas del clúster
    cluster_rhos = [rho_values[i] for i in window_indices]
    
    # Encontrar el índice dentro del cluster con el menor rho_value
    min_idx_in_cluster = np.argmin(cluster_rhos)
    
    # Obtener el índice real de la ventana
    min_window = window_indices[min_idx_in_cluster]
    
    print(f"Cluster {cluster}: ventana con menor rho_value = {min_window}, valor = {cluster_rhos[min_idx_in_cluster]}")    


metrics_list = []

X = np.array(x_train_loaded)
y = np.array(y_train_loaded)

for cluster, window_indices in clusters_dict.items():
    cluster_rhos = [rho_values[i] for i in window_indices]
    min_idx_in_cluster = np.argmin(cluster_rhos)
    ref_window_idx = window_indices[min_idx_in_cluster]
    print("Entreno con ventana: ", ref_window_idx)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(x_windows[ref_window_idx], y_windows[ref_window_idx])

    x_test_aux = np.empty((0, x_windows[0].shape[1]))
    y_test_aux = np.empty((0,), dtype=y_windows[0].dtype)

    for i in range(len(window_indices)):
        x_test_aux = np.vstack([x_windows[window_indices[i]], x_test_aux])
        y_test_aux = np.hstack([y_windows[window_indices[i]], y_test_aux])

    y_pred = rf_model.predict(x_test_aux)

    # Calcular métricas
    acc = accuracy_score(y_test_aux, y_pred)
    prec = precision_score(y_test_aux, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test_aux, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test_aux, y_pred, average='macro', zero_division=0)

    # Calcular FAR
    cm = confusion_matrix(y_test_aux, y_pred)
    # Para clasificación binaria: TN = cm[0,0], FP = cm[0,1]
    if cm.shape == (2,2):
        tn, fp, fn, tp = cm.ravel()
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    else:
        # Para multi-clase, FAR promedio macro
        far_per_class = []
        for i in range(len(cm)):
            fp = cm[:, i].sum() - cm[i,i]
            tn = cm.sum() - cm[i,:].sum() - cm[:,i].sum() + cm[i,i]
            far_per_class.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)
        far = np.mean(far_per_class)

    metrics_list.append([acc, prec, rec, f1, far])

# Promedio de todas las métricas
metrics_array = np.array(metrics_list)
avg_metrics = metrics_array.mean(axis=0)

print("Promedio Accuracy, Precision, Recall, F1-score, FAR:", avg_metrics)





"""
import seaborn as sns
import numpy as np

# Aquí 'window_indices' son los índices reales de tus ventanas: [0, 1, 2, ..., num_windows-1]
window_indices = list(range(num_windows))
data_2d = np.array(rho_values).reshape(-1, 1)  # valores de Spearman para el eje X

sns.set(style="whitegrid", context="notebook")
plt.figure(figsize=(12, 3))

scatter = plt.scatter(
    data_2d, 
    [0]*len(data_2d), 
    c=y_pred_cluster, 
    cmap='tab10', 
    s=200, 
    edgecolors='k', 
    alpha=0.9
)

# Agrupar ventanas por cluster
clusters_dict = {}
for idx, label in zip(window_indices, y_pred_cluster):
    clusters_dict.setdefault(label, []).append(idx)

# Leyenda personalizada
handles = []
labels = []
colors = scatter.cmap(scatter.norm(list(clusters_dict.keys())))

for (cluster, idxs), color in zip(clusters_dict.items(), colors):
    handles.append(plt.Line2D([0], [0], marker='o', color='w',
                              markerfacecolor=color, markeredgecolor='k',
                              markersize=10))
    labels.append(f"Cluster {cluster}: windows {','.join(map(str, idxs))}")

plt.legend(handles, labels, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)

plt.yticks([])
plt.xlabel('Spearman Correlation Coefficient', fontsize=12)
plt.title('DBSCAN Clustering of Windows', fontsize=14, weight='bold')
plt.grid(True, axis='x', linestyle='--', alpha=0.6)
plt.gca().set_facecolor('white')
plt.gcf().patch.set_facecolor('white')
plt.tight_layout()
plt.show()


plt.tight_layout()  # Ajusta márgenes
plt.savefig("dbscan_clusters.eps", format='eps', dpi=300)
plt.show()  # Muestra la figura




rf_model = DecisionTreeClassifier(criterion="entropy", max_depth=10000, random_state=42)
rf_model.fit(x_windows[window_to_evaluate], y_windows[window_to_evaluate])


accuracies_new=[]



for i in range(30000):
    fila = x_train_loaded[30000+i].reshape(1, -1)
    y_pred = rf_model.predict(fila)
    acc = accuracy_score(np.array([y_train_loaded[30000+i]]), y_pred)
    accuracies_new.append(acc)

plt.figure(figsize=(10, 4))
plt.plot(accuracies_new, color='blue', lw=1)
plt.xlabel('Iteración')
plt.ylabel('Accuracy')
plt.title('Accuracy of the Model Evaluated on 30,000-Instance Windows')
plt.grid(True)
plt.show()


print("Precision Final: ", y_pred)

"""




