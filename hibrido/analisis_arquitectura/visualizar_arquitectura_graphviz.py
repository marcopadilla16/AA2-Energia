"""
Script para visualizar la arquitectura del modelo CNN-LSTM usando Graphviz
Genera un diagrama de flujo de datos técnico
"""

try:
    from graphviz import Digraph
except ImportError:
    print("Instalando graphviz...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'graphviz'])
    from graphviz import Digraph

# Crear el gráfico
dot = Digraph(comment='CNN-LSTM Architecture', format='png')
dot.attr(rankdir='TB', size='12,20', nodesep='0.5', ranksep='0.7')

# Estilos
dot.attr('node', shape='box', style='rounded,filled', fontname='Courier', fontsize='9')

# Función para añadir nodo con estilo
def add_node(name, label, shape='box', color='lightblue', fontcolor='black'):
    dot.node(name, label, shape=shape, fillcolor=color, fontcolor=fontcolor, style='rounded,filled')

# ENTRADA
add_node('input', 'INPUT\n(batch, 30, 25)\n30 timesteps × 25 features', color='#E8F4F8')

# BLOQUE CNN 1
add_node('transpose1', 'Transpose\n(batch, 25, 30)', color='#FFD54F')
add_node('conv1', 'Conv1d(25→64, k=3, p=1)\n+ ReLU\n(batch, 64, 30)', color='#B3E5FC')
add_node('bn1', 'BatchNorm1d(64)\n(batch, 64, 30)', color='#81D4FA')
add_node('conv2', 'Conv1d(64→64, k=3, p=1)\n+ ReLU\n(batch, 64, 30)', color='#B3E5FC')
add_node('bn2', 'BatchNorm1d(64)\n(batch, 64, 30)', color='#81D4FA')
add_node('pool1', 'MaxPool1d(k=2)\n(batch, 64, 15)', color='#4FC3F7')
add_node('dropout1', 'Dropout(p=0.4)\n(batch, 64, 15)', color='#FFE0B2')

# BLOQUE CNN 2
add_node('conv3', 'Conv1d(64→128, k=3, p=1)\n+ ReLU\n(batch, 128, 15)', color='#B3E5FC')
add_node('bn3', 'BatchNorm1d(128)\n(batch, 128, 15)', color='#81D4FA')
add_node('conv4', 'Conv1d(128→128, k=3, p=1)\n+ ReLU\n(batch, 128, 15)', color='#B3E5FC')
add_node('bn4', 'BatchNorm1d(128)\n(batch, 128, 15)', color='#81D4FA')
add_node('pool2', 'MaxPool1d(k=2)\n(batch, 128, 7)', color='#4FC3F7')
add_node('dropout2', 'Dropout(p=0.4)\n(batch, 128, 7)', color='#FFE0B2')

# BLOQUE LSTM
add_node('transpose2', 'Transpose\n(batch, 7, 128)', color='#FFD54F')
add_node('lstm1', 'LSTM(128→64)\nnum_layers=1\n(batch, 7, 64)', color='#C8E6C9')
add_node('dropout3', 'Dropout(p=0.4)\n(batch, 7, 64)', color='#FFE0B2')
add_node('lstm2', 'LSTM(64→32)\nnum_layers=1\n(batch, 7, 32)', color='#C8E6C9')
add_node('dropout4', 'Dropout(p=0.4)\n(batch, 7, 32)', color='#FFE0B2')
add_node('select_last', 'Select Last Timestep\n(batch, 32)', color='#FFD54F')

# BLOQUE DENSE
add_node('fc1', 'Linear(32→64)\n+ ReLU\n(batch, 64)', color='#F8BBD0')
add_node('bn5', 'BatchNorm1d(64)\n(batch, 64)', color='#81D4FA')
add_node('dropout5', 'Dropout(p=0.5)\n(batch, 64)', color='#FFE0B2')
add_node('fc2', 'Linear(64→32)\n+ ReLU\n(batch, 32)', color='#F8BBD0')
add_node('bn6', 'BatchNorm1d(32)\n(batch, 32)', color='#81D4FA')
add_node('dropout6', 'Dropout(p=0.5)\n(batch, 32)', color='#FFE0B2')

# SALIDA
add_node('fc3', 'Linear(32→1)\n(batch, 1)', color='#F48FB1')
add_node('output', 'OUTPUT\nEnergy Consumption Prediction', color='#E8F4F8', shape='ellipse')

# CONECTAR NODOS - Entrada a CNN1
dot.edge('input', 'transpose1')
dot.edge('transpose1', 'conv1')
dot.edge('conv1', 'bn1')
dot.edge('bn1', 'conv2')
dot.edge('conv2', 'bn2')
dot.edge('bn2', 'pool1')
dot.edge('pool1', 'dropout1')

# CNN1 a CNN2
dot.edge('dropout1', 'conv3')
dot.edge('conv3', 'bn3')
dot.edge('bn3', 'conv4')
dot.edge('conv4', 'bn4')
dot.edge('bn4', 'pool2')
dot.edge('pool2', 'dropout2')

# CNN2 a LSTM
dot.edge('dropout2', 'transpose2')
dot.edge('transpose2', 'lstm1')
dot.edge('lstm1', 'dropout3')
dot.edge('dropout3', 'lstm2')
dot.edge('lstm2', 'dropout4')
dot.edge('dropout4', 'select_last')

# LSTM a Dense
dot.edge('select_last', 'fc1')
dot.edge('fc1', 'bn5')
dot.edge('bn5', 'dropout5')
dot.edge('dropout5', 'fc2')
dot.edge('fc2', 'bn6')
dot.edge('bn6', 'dropout6')
dot.edge('dropout6', 'fc3')
dot.edge('fc3', 'output')

# Renderizar
output_path = '/Users/carbonecar/maestria_ia/AAII/trabajo_practico/energia/hibrido/arquitectura_cnn_lstm_graphviz'
dot.render(output_path, cleanup=True)
print(f"Diagrama Graphviz guardado: {output_path}.png")

# También guardar el código DOT
with open('/Users/carbonecar/maestria_ia/AAII/trabajo_practico/energia/hibrido/arquitectura_cnn_lstm.dot', 'w') as f:
    f.write(dot.source)
print("Código DOT guardado: arquitectura_cnn_lstm.dot")
