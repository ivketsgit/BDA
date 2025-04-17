import random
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

    def visualize_flow_path(self, path):
        G = nx.DiGraph()
        for node in self.nodes:
            G.add_node(node.id)
            for neighbor in node.neighbors:
                G.add_edge(node.id, neighbor.id)

        pos = nx.spring_layout(G)  # Layout for better visualization
        edges_in_path = []
        for i in range(len(path) - 1):
            edges_in_path.append((path[i], path[i+1]))

        # Create the animation
        fig, ax = plt.subplots(figsize=(8, 8))

        def update(frame):
            ax.clear()
            edge_colors = ['gray'] * len(G.edges())
            edge_widths = [1] * len(G.edges())
            node_colors = ['lightblue'] * len(G.nodes())
            nodes_list = list(G.nodes())
            edges_list = list(G.edges())
            node_shapes = [node.shape for node in self.nodes]

            num_path_nodes = len(path)
            num_path_edges = len(edges_in_path)
            total_steps = 2 * num_path_edges + 1 if num_path_edges > 0 else num_path_nodes

            if not path:
                ax.set_title("Flow Path Visualization: Empty Path")
                nx.draw(G, pos, with_labels=True, node_color=node_colors, edge_color=edge_colors,
                        width=edge_widths, node_size=500, font_size=10, ax=ax, connectionstyle='arc3,rad=0.1')
                return

            current_step = frame % total_steps

            # Highlight nodes
            if current_step < total_steps and current_step % 2 == 0:
                node_index_in_path = current_step // 2
                if node_index_in_path < num_path_nodes:
                    node_id_to_highlight = path[node_index_in_path]
                    if node_id_to_highlight in nodes_list:
                        node_index_in_graph = nodes_list.index(node_id_to_highlight)
                        node_colors[node_index_in_graph] = 'orange'
                        ax.set_title(f"Flow Path Visualization: Highlighting Node {node_id_to_highlight}")

            # Highlight edges
            elif current_step > 0 and current_step < total_steps and current_step % 2 != 0:
                edge_index_in_path = (current_step - 1) // 2
                if edge_index_in_path < num_path_edges:
                    edge_to_highlight = edges_in_path[edge_index_in_path]
                    if edge_to_highlight in edges_list:
                        edge_index_in_graph = edges_list.index(edge_to_highlight)
                        edge_colors[edge_index_in_graph] = 'red'
                        edge_widths[edge_index_in_graph] = 3  # Make the edge thicker
                        ax.set_title(f"Flow Path Visualization: Highlighting Edge {edge_to_highlight}")
                    elif (edge_to_highlight[1], edge_to_highlight[0]) in edges_list and isinstance(G, nx.Graph):
                        edge_index_in_graph = edges_list.index((edge_to_highlight[1], edge_to_highlight[0]))
                        edge_colors[edge_index_in_graph] = 'red'
                        edge_widths[edge_index_in_graph] = 3
                        ax.set_title(f"Flow Path Visualization: Highlighting Edge {edge_to_highlight[1], edge_to_highlight[0]}")
                    elif isinstance(G, nx.DiGraph) and edge_to_highlight not in edges_list and (edge_to_highlight[1], edge_to_highlight[0]) not in edges_list:
                        print(f"Warning: Edge {edge_to_highlight} not found in the graph.")
                        ax.set_title(f"Flow Path Visualization: Edge Not Found")
                else:
                    ax.set_title(f"Flow Path Visualization: Ready")

            # Color the final node green
            if path and current_step == total_steps -1:
                final_node_id = path[-1]
                if final_node_id in nodes_list:
                    final_node_index = nodes_list.index(final_node_id)
                    node_colors[final_node_index] = 'green'
                    ax.set_title(f"Flow Path Visualization: Package Received at Node {final_node_id}")


            # nx.draw(
            #     G, pos, with_labels=True, node_color=node_colors, node_shape=node_shapes, edge_color=edge_colors,
            #     width=edge_widths, node_size=500, font_size=10, ax=ax, connectionstyle='arc3,rad=0.1'
            # )
            shape_groups = defaultdict(list)
            for node, shape in zip(G.nodes(), node_shapes):
                shape_groups[shape].append(node)

            shape_groups = dict(shape_groups)

            for shape, nodes in shape_groups.items():
                nx.draw_networkx_nodes(
                    G,
                    pos,
                    nodelist=nodes,
                    node_color=[node_colors[list(G.nodes()).index(n)] for n in nodes],
                    node_shape=shape,
                    node_size=500,
                    ax=ax
                )

            # Draw edges and labels
            nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, width=edge_widths, connectionstyle='arc3,rad=0.1')
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=10)


        num_path_nodes = len(path)
        num_path_edges = len(edges_in_path)
        num_frames = 2 * num_path_edges + 1 if num_path_edges > 0 else num_path_nodes
        ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=1000, repeat=True)
        plt.show()


def generate_list(n, x, y):
    result = []
    while len(result) < n:
        num = random.randint(0, x)
        if num != y:
            result.append(num)
    return result

