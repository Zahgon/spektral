import tensorflow as tf

from spektral.layers import ops
from spektral.layers.convolutional.conv import Conv
from spektral.utils.convolution import gcn_filter, incidence_matrix, line_graph


class CensNetConv(Conv):

    def __init__(
        self,
        node_channels,
        edge_channels,
        activation=None,
        use_bias=True,
        kernel_initializer="glorot_uniform",
        node_initializer="glorot_uniform",
        edge_initializer="glorot_uniform",
        bias_initializer="zeros",
        kernel_regularizer=None,
        node_regularizer=None,
        edge_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        node_constraint=None,
        edge_constraint=None,
        bias_constraint=None,
        **kwargs,
    ):
        super().__init__(
            activation=activation,
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            activity_regularizer=activity_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            **kwargs,
        )

        self.node_channels = node_channels
        self.edge_channels = edge_channels

        self.__node_initializer = tf.keras.initializers.get(node_initializer)
        self.__node_regularizer = tf.keras.regularizers.get(node_regularizer)
        self.__node_constraint = tf.keras.constraints.get(node_constraint)

        self.__edge_initializer = tf.keras.initializers.get(edge_initializer)
        self.__edge_regularizer = tf.keras.regularizers.get(edge_regularizer)
        self.__edge_constraint = tf.keras.constraints.get(edge_constraint)

    def build(self, input_shape):
        pass

    def _bias_and_activation(self, pre_activation, *, bias_weights, mask=None):
        pass

    def _propagate_nodes(self, inputs, mask=None):
        pass

    def _propagate_edges(self, inputs, mask=None):
        pass

    def call(self, inputs, mask=None):
        pass

    @property
    def config(self):
        pass

    @staticmethod
    def preprocess(adjacency):
        laplacian = gcn_filter(adjacency)
        incidence = incidence_matrix(adjacency)
        edge_laplacian = gcn_filter(line_graph(incidence).numpy())

        return laplacian, edge_laplacian, incidence
