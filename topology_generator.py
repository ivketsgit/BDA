import random
from nodes_datastructure import Node
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.animation as animation

class Topology:
    def __init__(self, amount_of_nodes, list_with_file_names):
        self.amount_of_nodes = amount_of_nodes
        self.list_with_file_names = list_with_file_names
        self.nodes = self.gen_nodes()

    def gen_nodes(self):
        list_with_nodes = []
        for i in range(0, self.amount_of_nodes):
            node = Node(i, self.list_with_file_names[i])
            list_with_nodes.append(node)
        return list_with_nodes
    
    def make_FULLY_CONNECTED_NETWORK(self):
        for node in self.nodes:
            for node_neighbor in self.nodes:
                if node != node_neighbor:
                    node.add_Neighbor(node_neighbor)

    def make_STAR_STRUCTURE(self, chosen_id = None):
        if chosen_id == None:
            star_node_index = random.randint(1, self.amount_of_nodes)  
        else:
            star_node_index = chosen_id
        star_node = self.nodes[star_node_index - 1]
        for node_neighbor in self.nodes:
            star_node.add_Neighbor(node_neighbor)

    def make_RING_STRUCTURE(self):
        for index, node in enumerate(self.nodes):
            node.add_Neighbor(self.nodes[(index - 1) % self.amount_of_nodes])
            node.add_Neighbor(self.nodes[(index + 1) % self.amount_of_nodes])

    def make_RANDOM_STRUCTURE(self, min_number_neighbors):
        for node in self.nodes:
            amount_of_neighbors = random.randint(min_number_neighbors, self.amount_of_nodes) - len(node.neighbors)
            neighbor_ids = generate_list(amount_of_neighbors, self.amount_of_nodes - 1, node.id)
            for neighbor_id in neighbor_ids:
                node.add_Neighbor(self.nodes[neighbor_id])
    
    def train_mls_warmup(self):
        for node in self.nodes:
            node.train_ml_warmup()
    
    def train_mls(self):
        for node in self.nodes:
            node.train_ml()

    def update_parameters(self):
        for node in self.nodes:
            node.updated_own_parameters()

    def visualize_network(self, structure_type="FULLY_CONNECTED"):
        G = nx.Graph()
        for node in self.nodes:
            G.add_node(node.id)
            for neighbor in node.neighbors:
                G.add_edge(node.id, neighbor.id)

        plt.figure(figsize=(8, 8))
        pos = nx.spring_layout(G)  # Layout for better visualization
        nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=500, font_size=10)
        plt.title(f"Network Visualization: {structure_type}")
        plt.show()

    def visualize_flow(self, start_node_id, end_node_id):
        G = nx.DiGraph()
        for node in self.nodes:
            G.add_node(node.id)
            for neighbor in node.neighbors:
                G.add_edge(node.id, neighbor.id)

        pos = nx.spring_layout(G)  # Layout for better visualization

        # Create the animation
        fig, ax = plt.subplots(figsize=(8, 8))

        # Get the position of the start and end nodes
        if start_node_id not in pos or end_node_id not in pos:
            print("Error: Start or end node not found in the graph.")
            return

        start_pos = pos[start_node_id]
        end_pos = pos[end_node_id]

        # Create a visual representation of the data package (e.g., a red circle)
        data_package, = ax.plot([], [], 'ro', markersize=10)

        def update(frame):
            ax.clear()

            # Draw the static graph
            nx.draw(
                G, pos, with_labels=True, node_color='lightblue', edge_color='gray',
                node_size=500, font_size=10, ax=ax
            )

            # Calculate the position of the data package based on the frame
            num_frames = 20  # Adjust for speed and smoothness
            if frame < num_frames:
                fraction = frame / (num_frames - 1)
                x = start_pos[0] + fraction * (end_pos[0] - start_pos[0])
                y = start_pos[1] + fraction * (end_pos[1] - start_pos[1])
                data_package.set_data([x], [y])
            elif frame == num_frames:
                data_package.set_data([end_pos[0]], [end_pos[1]]) # Ensure it reaches the end node

            ax.set_title(f"Flow Visualization: {start_node_id} -> {end_node_id}")
            return data_package,

        # Determine the number of frames for the animation
        num_frames = 21 # One extra frame to stay at the end node

        ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=50, repeat=False) # Adjust interval for speed
        plt.show()
        
def generate_list(n, x, y):
    result = []
    while len(result) < n:
        num = random.randint(0, x)
        if num != y:
            result.append(num)
    return result

