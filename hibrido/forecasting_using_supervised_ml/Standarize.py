"""
Usamos esta clase para estandrizar y dividir entre validacion, training y test. 
Trainning: se usa para entrenar el modelo
Validation: se usa para ajustar hiperparametros durante las epocas de entrenamiento
Test: se usa para evaluar el modelo final
"""

class Strandarize: 
    def __init__(self,df,split=0.1):
        self.data = df
        self.split = split

    def split_data(self):
        n= int(len(self.data) * self.split)
        train,test =self.data.iloc[:-n],self.data.iloc[-n:]