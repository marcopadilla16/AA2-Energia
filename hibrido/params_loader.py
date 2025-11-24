"""
Para cargar los parametros desde un archivo JSON.
"""
import json
class ParamsLoader:
    """Clase para cargar parámetros desde un archivo JSON.
    """
    
    def __init__(self, file_path: str='params.json'):
        self.file_path = file_path
        self.params=self.__load_params()


    def __load_params(self) -> dict:
        """Carga los parámetros desde el archivo JSON.

        Returns:
            dict: Diccionario con los parámetros cargados.
        """
        with open(self.file_path, 'r') as f:
            params = json.load(f)
        return params