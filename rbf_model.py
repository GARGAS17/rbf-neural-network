"""
Implementación de la Red Neuronal de Función de Base Radial (RBF)
Incluye todas las operaciones matemáticas según la teoría
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error


class RBFNetwork:
    """
    Red Neuronal de Función de Base Radial (RBF)
    
    Parámetros:
    -----------
    num_centers : int
        Número de centros radiales (neuronas en capa oculta)
    activation : str
        Tipo de función de activación ('d² * ln(d)' o 'Gaussiana')
    center_method : str
        Método de inicialización de centros ('Aleatorio' o 'K-means')
    error_optimo : float
        Error de aproximación óptimo para convergencia
    """
    
    def __init__(self, num_centers=2, activation='d² * ln(d)', 
                 center_method='Aleatorio', error_optimo=0.1):
        self.num_centers = num_centers
        self.activation = activation
        self.center_method = center_method
        self.error_optimo = error_optimo
        
        self.centers = None
        self.weights = None
        self.trained = False
    
    def _initialize_centers(self, X):
        """
        Inicializa los centros radiales
        
        Parámetros:
        -----------
        X : array-like, shape (n_samples, n_features)
            Datos de entrada
        """
        if self.center_method == 'Aleatorio':
            # Seleccionar centros aleatorios dentro del rango de los datos
            min_vals = X.min(axis=0)
            max_vals = X.max(axis=0)
            self.centers = np.random.uniform(
                low=min_vals,
                high=max_vals,
                size=(self.num_centers, X.shape[1])
            )
        
        elif self.center_method == 'K-means':
            # Usar K-means para encontrar centros óptimos
            kmeans = KMeans(n_clusters=self.num_centers, random_state=42, n_init=10)
            kmeans.fit(X)
            self.centers = kmeans.cluster_centers_
        
        else:
            raise ValueError(f"Método de centros no reconocido: {self.center_method}")
    
    def _calculate_distances(self, X):
        """
        Calcula las distancias euclidianas entre patrones y centros
        
        Parámetros:
        -----------
        X : array-like, shape (n_samples, n_features)
            Datos de entrada
        
        Retorna:
        --------
        distances : array-like, shape (n_samples, num_centers)
            Matriz de distancias
        """
        n_samples = X.shape[0]
        distances = np.zeros((n_samples, self.num_centers))
        
        for i in range(n_samples):
            for j in range(self.num_centers):
                # D_pj = sqrt(sum((X_p - R_j)^2))
                distances[i, j] = np.sqrt(np.sum((X[i] - self.centers[j]) ** 2))
        
        return distances
    
    def _activation_function(self, distances):
        """
        Aplica la función de activación de base radial
        
        Parámetros:
        -----------
        distances : array-like, shape (n_samples, num_centers)
            Matriz de distancias
        
        Retorna:
        --------
        activations : array-like, shape (n_samples, num_centers)
            Matriz de activaciones
        """
        activations = np.zeros_like(distances)
        
        if self.activation == 'd² * ln(d)':
            # FA(d) = d^2 * ln(d)
            # Evitar log(0) añadiendo un pequeño epsilon
            epsilon = 1e-10
            distances_safe = np.maximum(distances, epsilon)
            activations = (distances_safe ** 2) * np.log(distances_safe)
        
        elif self.activation == 'Gaussiana':
            # FA(d) = exp(-d^2 / (2 * sigma^2))
            # Usar sigma como la distancia media entre centros
            if self.num_centers > 1:
                center_distances = []
                for i in range(self.num_centers):
                    for j in range(i + 1, self.num_centers):
                        center_distances.append(
                            np.sqrt(np.sum((self.centers[i] - self.centers[j]) ** 2))
                        )
                sigma = np.mean(center_distances) if center_distances else 1.0
            else:
                sigma = 1.0
            
            activations = np.exp(-(distances ** 2) / (2 * sigma ** 2))
        
        else:
            raise ValueError(f"Función de activación no reconocida: {self.activation}")
        
        return activations
    
    def _build_interpolation_matrix(self, X):
        """
        Construye la matriz de interpolación Φ (A)
        
        Parámetros:
        -----------
        X : array-like, shape (n_samples, n_features)
            Datos de entrada
        
        Retorna:
        --------
        A : array-like, shape (n_samples, num_centers + 1)
            Matriz de interpolación con columna de unos (umbrales)
        """
        # Calcular distancias
        distances = self._calculate_distances(X)
        
        # Aplicar función de activación
        activations = self._activation_function(distances)
        
        # Agregar columna de unos para el umbral (W0)
        ones = np.ones((X.shape[0], 1))
        A = np.hstack([ones, activations])
        
        return A
    
    def train(self, X, y, max_iterations=1):
        """
        Entrena la red RBF usando mínimos cuadrados
        
        Parámetros:
        -----------
        X : array-like, shape (n_samples, n_features)
            Datos de entrada
        y : array-like, shape (n_samples, n_outputs)
            Datos de salida deseados
        max_iterations : int
            Número máximo de iteraciones (para compatibilidad)
        
        Retorna:
        --------
        history : dict
            Diccionario con métricas del entrenamiento
        """
        # Inicializar centros si no están definidos
        if self.centers is None:
            self._initialize_centers(X)
        
        # Construir matriz de interpolación
        A = self._build_interpolation_matrix(X)
        
        # Resolver para los pesos usando mínimos cuadrados
        # W = (A^T * A)^(-1) * A^T * Y
        try:
            self.weights = np.linalg.lstsq(A, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            # Si falla, usar pseudoinversa
            self.weights = np.linalg.pinv(A) @ y
        
        self.trained = True
        
        # Calcular métricas
        y_pred = self.predict(X)
        
        # Error General (EG)
        eg = np.mean(np.abs(y - y_pred))
        
        # MAE
        mae = mean_absolute_error(y, y_pred)
        
        # RMSE
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        
        history = {
            'EG': eg,
            'MAE': mae,
            'RMSE': rmse,
            'converged': eg <= self.error_optimo
        }
        
        return history
    
    def predict(self, X):
        """
        Realiza predicciones con la red entrenada
        
        Parámetros:
        -----------
        X : array-like, shape (n_samples, n_features)
            Datos de entrada
        
        Retorna:
        --------
        y_pred : array-like, shape (n_samples, n_outputs)
            Predicciones
        """
        if not self.trained:
            raise ValueError("El modelo debe ser entrenado antes de predecir")
        
        # Construir matriz de interpolación
        A = self._build_interpolation_matrix(X)
        
        # Y_r = A * W
        y_pred = A @ self.weights
        
        return y_pred
    
    def get_interpolation_matrix(self, X):
        """
        Obtiene la matriz de interpolación para visualización
        
        Parámetros:
        -----------
        X : array-like, shape (n_samples, n_features)
            Datos de entrada
        
        Retorna:
        --------
        A : array-like, shape (n_samples, num_centers + 1)
            Matriz de interpolación
        """
        return self._build_interpolation_matrix(X)
    
    def get_config(self):
        """
        Obtiene la configuración del modelo
        
        Retorna:
        --------
        config : dict
            Diccionario con la configuración
        """
        return {
            'num_centers': self.num_centers,
            'activation': self.activation,
            'center_method': self.center_method,
            'error_optimo': self.error_optimo,
            'centers': self.centers.tolist() if self.centers is not None else None,
            'weights': self.weights.tolist() if self.weights is not None else None,
            'trained': self.trained
        }
    
    def set_config(self, config):
        """
        Establece la configuración del modelo
        
        Parámetros:
        -----------
        config : dict
            Diccionario con la configuración
        """
        self.num_centers = config['num_centers']
        self.activation = config['activation']
        self.center_method = config['center_method']
        self.error_optimo = config['error_optimo']
        self.centers = np.array(config['centers']) if config['centers'] is not None else None
        self.weights = np.array(config['weights']) if config['weights'] is not None else None
        self.trained = config['trained']
