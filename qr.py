import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def aproximar_poligono(c):
    peri = cv2.arcLength(c, True)
    return cv2.approxPolyDP(c, 0.05 * peri, True)

def aplicar_homografia(puntos, img_rotada, padding):
    """
    Wrapper para aplicar homografía y rectificar la imagen del QR 
    permitiendo especificar el padding a aplicar en los vertices.
    """
    P_TL = puntos[0]
    P_TR = puntos[1]
    P_BR = puntos[2]
    P_BL = puntos[3]

    # Calcular los vectores de las diagonales
    V_TL_BR = P_BR - P_TL
    V_TR_BL = P_BL - P_TR

    # Normalizar los vectores (obtener versores)
    V_TL_BR /= np.linalg.norm(V_TL_BR)
    V_TR_BL /= np.linalg.norm(V_TR_BL)

    # Aplicar padding a los 4 puntos, en la dirección de las diagonales correspondientes
    P_TL -= (padding * V_TL_BR)
    P_BR += (padding * 2 * V_TL_BR)
    P_TR -= (padding * V_TR_BL)
    P_BL += (padding * V_TR_BL)

    # Calcular puntos de destino
    ancho = int(max(np.linalg.norm(puntos[0] - puntos[1]),
                    np.linalg.norm(puntos[2] - puntos[3])))
    alto = int(max(np.linalg.norm(puntos[0] - puntos[3]),
                   np.linalg.norm(puntos[1] - puntos[2])))

    puntos_destino = np.array([
        [0, 0],              
        [ancho - 1, 0],      
        [ancho - 1, alto - 1], 
        [0, alto - 1]        
    ], dtype=np.float32)

    # Calcular y aplicar Homografía
    M_h, _ = cv2.findHomography(puntos, puntos_destino)

    qr_rectificado = cv2.warpPerspective(img_rotada, M_h, (ancho, alto))
    
    plt.imshow(qr_rectificado, cmap='gray', vmin=0, vmax=255)
    plt.title('QR Rectificado')
    plt.axis('off')
    plt.show()

    return qr_rectificado

def verificar_qr(img):
    """
    Verifica la existencia de los 3 patrones de anclaje (find patterns) de un QR 
    analizando la jerarquía de contornos en la imagen recortada.
    Retorna una tupla (es_qr, centros_patrones, poligonos_patrones)
    """
    img_binaria = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 0)

    contornos, hierarchy = cv2.findContours(
        img_binaria,
        cv2.RETR_TREE, 
        cv2.CHAIN_APPROX_SIMPLE
    )

    hierarchy = hierarchy[0]
    candidatos = []

    for i, c in enumerate(contornos):
        nivel = 1
        poligono = aproximar_poligono(c) 
        if len(poligono) != 4: continue # Si su aproximación no tiene 4 vertices, no es un patrón de anclaje
        c_idx = hierarchy[i][2]
        while c_idx != -1:
            nivel += 1
            c_idx = hierarchy[c_idx][2] # Pasa a ser su hijo

        if nivel == 3: # Encontré un posible patrón de anclaje (3 niveles de contornos anidados)
            M = cv2.moments(c)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                parent_index = hierarchy[i][3]
                # Guarda el candidato: centro, area, índice del padre, vertices
                candidatos.append({
                    "centro": np.array([cX, cY], dtype=np.float32),
                    "area": cv2.contourArea(c),
                    "parent": parent_index,
                    "poligono": poligono
                })
    if len(candidatos) < 3:
        print("No se encontraron suficientes candidatos a patrones.")
        return False, [], []
    
    df = pd.DataFrame(candidatos)
    
    centros_patrones = []
    poligonos_patrones = []

    for parent_idx, group in df.groupby('parent'):
        img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        centros_patrones = []
        poligonos_patrones = []
        if len(group) < 3:
            continue
        areas = group['area'].values
        median_area = np.median(areas)
        # Asumiendo que los 3 patrones de anclaje tienen áreas similares
        # Y que la mediana de los candidatos es realmente un patrón válido (uno de los cuadrados)
        min_area_tol = median_area * 0.5
        max_area_tol = median_area * 1.5
        # Me quedo con los candidatos que están dentro del rango de área tolerable
        # hopefully serán los 3 patrones de anclaje.
        group = group[(group['area'] >= min_area_tol) & 
                               (group['area'] <= max_area_tol)]

        for idx, square in group.iterrows():
            centros_patrones.append(square['centro'])
            poligonos_patrones.append(square['poligono'])
            cv2.circle(img_color, tuple(square['centro'].astype(int)), 5, (255,0,0), -1)

        if len(centros_patrones) == 3: 
            break

    plt.imshow(img_color, cmap='gray')
    plt.show()

    return len(centros_patrones) == 3, centros_patrones, poligonos_patrones
    

def obtener_orientacion(centros_patrones, poligonos_patrones, rot_pivot):
    '''
    Dados los centros y polígonos de los patrones de anclaje detectados,
    determina la orientación correcta de los patrones y  los puntos
    de los 4 vértices del QR en el orden: TL, TR, BR, BL.
    '''
    centros_patrones = np.array(centros_patrones, dtype=np.float32)
    poligonos_patrones = np.array(poligonos_patrones, dtype=np.float32)

    rotation_needed=0
    # Rotar los supuestos patrones de anclaje y sus poligonos de aproximación
    # hasta encontrar la orientación correcta
    for _ in range(4):
        M_rot_2x3 = cv2.getRotationMatrix2D(rot_pivot, rotation_needed, 1.0)

        ### Rotar los Polígonos  
        # Aplanar y homogeneizar
        all_points_poly = poligonos_patrones.reshape(-1, 2) # (12, 2)
        ones_poly = np.ones((all_points_poly.shape[0], 1), dtype=np.float32)
        homogeneous_points_poly = np.hstack((all_points_poly, ones_poly)) # (12, 3)

        # Aplicar Transformación (M @ P.T)
        rotated_points_T_poly = M_rot_2x3 @ homogeneous_points_poly.T # (2, 12)
        
        # Reformar a la estructura original
        rotated_points_poly = rotated_points_T_poly.T # (12, 2)
        poligonos_patrones_rotados = rotated_points_poly.reshape(3, 4, 2) # (3, 4, 2)

        ### Rotar los Centros
        # Homogeneizar
        ones_centers = np.ones((centros_patrones.shape[0], 1), dtype=np.float32)
        homogeneous_points_centers = np.hstack((centros_patrones, ones_centers)) # (3, 3)

        # Aplicar Transformación (M @ P.T)
        rotated_points_T_centers = M_rot_2x3 @ homogeneous_points_centers.T # (2, 3)
        
        # Reformar a la estructura original
        centros_patrones_rotados = rotated_points_T_centers.T # (3, 2)
        
        ###############################################################
        # Verificar la orientación correcta de los patrones de anclaje

        sums = centros_patrones_rotados.sum(axis=1)
        ptl_index = np.argmin(sums)
        remaining_indices = [idx for idx in range(3) if idx != ptl_index]
        idx_A, idx_B = remaining_indices
        
        # Clasificar los dos anclajes restantes (A y B)
        # comparando sus centroides para ver cuál es TR y cuál es BL
        P_A_center = centros_patrones_rotados[idx_A]
        P_B_center = centros_patrones_rotados[idx_B]

        ptr_index, pbl_index = (0, 0)
        # El que esté más "arriba" (menor 'y') es el TR
        if P_A_center[1] < P_B_center[1]:
            ptr_index = idx_A
            pbl_index = idx_B
        else:
            ptr_index = idx_B
            pbl_index = idx_A

        # Obtener los poligonos de cada patrón
        TL_poly = poligonos_patrones_rotados[ptl_index] # (4, 2)
        TR_poly = poligonos_patrones_rotados[ptr_index] # (4, 2)
        BL_poly = poligonos_patrones_rotados[pbl_index] # (4, 2)
        
        # Para el anclaje TL, queremos su vértice TL (min x+y)
        P_TL = TL_poly[np.argmin(TL_poly.sum(axis=1))]

        # Para el anclaje TR, queremos su vértice TR (max x-y)
        tr_diffs = TR_poly[:, 0] - TR_poly[:, 1]
        P_TR = TR_poly[np.argmax(tr_diffs)]

        # Para el anclaje BL, queremos su vértice BL (max x-y)
        bl_diffs = BL_poly[:, 1] - BL_poly[:, 0] # y - x
        P_BL = BL_poly[np.argmax(bl_diffs)]

        # Chequear si la distancia entre P_TR y P_TL
        # es mayor que la distancia entre P_TL y P_BL
        P_TR_BL_dist = np.linalg.norm(P_TR - P_BL)
        P_TL_TR_dist = np.linalg.norm(P_TL - P_TR)
        P_TL_BL_dist = np.linalg.norm(P_TL - P_BL)

        if P_TR[0] < P_TL[0] or P_BL[1] < P_TL[1] or P_TR_BL_dist < max(P_TL_TR_dist, P_TL_BL_dist):
            # No está bien orientado, rotar 90 grados más
            rotation_needed += 90
            continue
        break
    
    # Estimar P_BR, cuarto vértice del QR
    P_BR = P_TR + (P_BL - P_TL) 

    puntos = np.array([P_TL, P_TR, P_BR, P_BL])

    return rotation_needed, puntos


if __name__ == "__main__":
    img = cv2.imread('qr_and_phone.png', cv2.IMREAD_GRAYSCALE)
    es_qr, centros, poligonos = verificar_qr(img)

    if not es_qr:
        print('No pude detectar ningún QR en la imagen')
        exit()
    
    h, w = img.shape[:2]
    img_pivot = tuple(np.array([w//2, h//2], dtype=np.float32))
    
    rot, puntos = obtener_orientacion(centros, poligonos, img_pivot)
    
    M_rot_qr = cv2.getRotationMatrix2D(img_pivot, rot, 1.0)
    qr_rotado = cv2.warpAffine(img, M_rot_qr, (w, h))

    detector_qr = cv2.QRCodeDetector()
    data = None
    padding_values = [5,10,15,20,25,30]
    for p in padding_values:
        data, _, _ = detector_qr.detectAndDecode(
            aplicar_homografia(puntos, qr_rotado, p))
        if data:
            break
    
    if data:
        print(f'QR decodificado: {data}')
    else:
        print('No pude decodificar el QR')