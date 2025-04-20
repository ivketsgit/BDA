import random
import numpy as np
from nodes_datastructure import Node
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import defaultdict



class Topology:
    def __init__(self, amount_of_nodes, list_with_file_names,nodes=False,shape='o'):
        self.amount_of_nodes = amount_of_nodes
        self.list_with_file_names = list_with_file_names
        if nodes == False:
            self.nodes = self.gen_nodes(shape)
        else:
            self.nodes = nodes
            for node in nodes:
                node.shape = shape

    def gen_nodes(self, shape):
        list_with_nodes = []
        for i in range(0, self.amount_of_nodes):
            node = Node(i, self.list_with_file_names[i], shape)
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
    
    def make_CLUSTER_STRUCTURE(self, sizes_clusters, min_number_neighbors):
        if sum(sizes_clusters) > len(self.nodes):
            raise ValueError("Not enough elements in the list to create subsets of the given sizes.")

        node_groups = ['o','s','^','D','v','<','>','h']

        subsets = []
        start = 0
        for shape_index, size in enumerate(sizes_clusters):
            subset_nodes = self.nodes[start:start+size]
            subset_file_names = self.nodes[start:start+size]
            topology = Topology(size, subset_file_names, subset_nodes, node_groups[shape_index])
            topology.make_FULLY_CONNECTED_NETWORK()
            if len(subset_nodes) < size:
                raise ValueError("Not enough elements to complete the subset.")
            subsets.append(subset_nodes)
            start += size
            
        subset_random_nodes = self.nodes[start:self.amount_of_nodes]
        subset_random_file_names = self.nodes[start:self.amount_of_nodes]
        topology = Topology(self.amount_of_nodes - start, subset_random_file_names, subset_random_nodes, node_groups[len(sizes_clusters)])
        topology.make_RANDOM_STRUCTURE(min_number_neighbors)

        #connect cluster with random nodes of the 
        for subset in subsets:
            num_to_select = random.randint(1, len(subset))  # at least one
            selected = random.sample(subset, num_to_select)
            for node in selected:
                num_to_select = random.randint(1, len(subset_random_nodes))
                selected_random_part = random.sample(subset_random_nodes, num_to_select)
                for node_neighbor in selected_random_part:
                    node.add_Neighbor(node_neighbor)
        
    def train_mls_warmup(self):
        for node in self.nodes:
            print(f"Start training warmup for node {node.id}")
            node.train_ml_warmup()
    
    def train_mls(self):
        for node in self.nodes:
            node.train_ml()

    def update_parameters(self):
        for node in self.nodes:
            node.updated_own_parameters()

    def get_avg_score(self):
        scores = [node.score for node in self.nodes]
        return np.average(scores)
    
    def visualize_network(self, structure_type="FULLY_CONNECTED", filename = ''):
        G = nx.Graph()
        for node in self.nodes:
            G.add_node(node.id)
            for neighbor in node.neighbors:
                G.add_edge(node.id, neighbor.id)

        plt.figure(figsize=(8, 8))
        pos = nx.spring_layout(G)  # Layout for better visualization
        nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=500, font_size=10)
        plt.title(f"Network Visualization: {structure_type}")
        plt.savefig(filename)
        plt.show()

    def visualize_information_flow(self, start_node_id, filepath = ''):
        G = nx.DiGraph()
        for node in self.nodes:
            G.add_node(node.id)
            for neighbor in node.neighbors:
                G.add_edge(node.id, neighbor.id)

        pos = nx.spring_layout(G)  # Layout for better visualization
        visited = set()
        flow_steps = []

        def bfs(start_id):
            queue = [start_id]
            visited.add(start_id)
            flow_steps.append(([], [start_id]))  # Initial step: highlight starting node
            while queue:
                current_level = queue[:]
                queue = []
                current_edges = []
                current_nodes = []
                for node_id in current_level:
                    for neighbor in self.nodes[node_id].neighbors:
                        if neighbor.id not in visited:
                            visited.add(neighbor.id)
                            queue.append(neighbor.id)
                            current_edges.append((node_id, neighbor.id))
                            current_nodes.append(neighbor.id)
                if current_edges:
                    flow_steps.append((current_edges, []))  # Highlight edges
                if current_nodes:
                    flow_steps.append(([], current_nodes))  # Highlight nodes

        bfs(start_node_id)

        # Create the animation
        fig, ax = plt.subplots(figsize=(8, 8))

        def update(frame):
            ax.clear()
            edge_colors = ['gray'] * len(G.edges())
            edge_widths = [1] * len(G.edges())
            node_colors = ['lightblue'] * len(G.nodes())
            nodes_list = list(G.nodes())
            edges_list = list(G.edges())

            if frame < len(flow_steps):
                edges_to_highlight, nodes_to_highlight = flow_steps[frame]

                # Highlight edges
                for edge_to_highlight in edges_to_highlight:
                    if edge_to_highlight in edges_list:
                        edge_index_in_graph = edges_list.index(edge_to_highlight)
                        edge_colors[edge_index_in_graph] = 'red'
                        edge_widths[edge_index_in_graph] = 3

                # Highlight nodes
                for node_id_to_highlight in nodes_to_highlight:
                    if node_id_to_highlight in nodes_list:
                        node_index_in_graph = nodes_list.index(node_id_to_highlight)
                        node_colors[node_index_in_graph] = 'orange'

            # Highlight the starting node
            if start_node_id in nodes_list:
                start_node_index = nodes_list.index(start_node_id)
                node_colors[start_node_index] = 'green'

            nx.draw(
                G, pos, with_labels=True, node_color=node_colors, edge_color=edge_colors,
                width=edge_widths, node_size=500, font_size=10, ax=ax, connectionstyle='arc3,rad=0.1'
            )
            # ax.set_title(f"Information Flow: Frame {frame + 1}/{len(flow_steps)}")

        ani = animation.FuncAnimation(fig, update, frames=len(flow_steps), interval=1000, repeat=True)
        animation.Animation.save(ani,filepath)
        plt.show()


def generate_list(n, x, y):
    result = []
    while len(result) < n:
        num = random.randint(0, x)
        if num != y:
            result.append(num)
    return result

