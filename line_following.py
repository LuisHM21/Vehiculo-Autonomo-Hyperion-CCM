#!/usr/bin/env python3
# encoding: utf-8

# Seguimiento de línea

import os
import cv2
import math
import rclpy
import queue
import threading
import numpy as np

import sdk.pid as pid
import sdk.common as common
import sdk.yaml_handle as yaml_handle

from rclpy.node import Node
from app.common import Heart
from cv_bridge import CvBridge
from app.common import ColorPicker

from geometry_msgs.msg import Twist
from std_srvs.srv import SetBool, Trigger
from sensor_msgs.msg import Image, LaserScan
from interfaces.srv import SetPoint, SetFloat64
from rclpy.qos import QoSProfile, QoSReliabilityPolicy

from ros_robot_controller_msgs.msg import (
    MotorsState,
    SetPWMServoState,
    PWMServoState
)

from large_models_msgs.srv import SetString
from std_msgs.msg import Bool


# Ángulo de escaneo del LiDAR
MAX_SCAN_ANGLE = 240


class LineFollower:

    def __init__(self, color, node, set_color=None):

        self.node = node
        self.set_color = set_color  # Nombre del color objetivo

        self.target_lab = None
        self.target_rgb = None

        # Obtener tipo de cámara
        self.camera_type = os.environ['DEPTH_CAMERA_TYPE']

        if color is not None:
            self.target_lab, self.target_rgb = color

        # Cargar configuración LAB
        self.lab_data = yaml_handle.get_yaml_data(
            yaml_handle.lab_file_path
        )

        # Regiones de interés (ROI)
        if (
            os.environ['DEPTH_CAMERA_TYPE'] == 'ascamera'
            or os.environ['DEPTH_CAMERA_TYPE'] == 'aurora'
        ):

            self.rois = (
                (0.9, 0.95, 0, 1, 0.7),
                (0.8, 0.85, 0, 1, 0.2),
                (0.7, 0.75, 0, 1, 0.1)
            )

        else:

            self.rois = (
                (0.81, 0.83, 0, 1, 0.7),
                (0.69, 0.71, 0, 1, 0.2),
                (0.57, 0.59, 0, 1, 0.1)
            )

        self.weight_sum = 1.0

        # Contador de pérdida de objetivo
        self.lost_target_count = 0

    @staticmethod
    def get_area_max_contour(contours, threshold=100):
        """
        Obtiene el contorno con mayor área.
        """

        contour_area = zip(
            contours,
            tuple(map(lambda c: math.fabs(cv2.contourArea(c)), contours))
        )

        contour_area = tuple(
            filter(lambda c_a: c_a[1] > threshold, contour_area)
        )

        if len(contour_area) > 0:
            max_c_a = max(contour_area, key=lambda c_a: c_a[1])
            return max_c_a

    def __call__(self, image, result_image, threshold):

        centroid_sum = 0

        h, w = image.shape[:2]

        if os.environ['DEPTH_CAMERA_TYPE'] == 'ascamera':
            w = w + 200

        # Determinar el rango de color
        if self.set_color is None:

            # Usar color seleccionado manualmente
            min_color = [
                int(self.target_lab[0] - 50 * threshold * 2),
                int(self.target_lab[1] - 50 * threshold),
                int(self.target_lab[2] - 50 * threshold)
            ]

            max_color = [
                int(self.target_lab[0] + 50 * threshold * 2),
                int(self.target_lab[1] + 50 * threshold),
                int(self.target_lab[2] + 50 * threshold)
            ]

        else:

            try:

                # Seleccionar tipo de cámara
                if (
                    self.camera_type == 'aurora'
                    or self.camera_type == 'ascamera'
                ):
                    camera_type = 'Stereo'
                else:
                    camera_type = 'Mono'

                if (
                    'lab' in self.lab_data
                    and camera_type in self.lab_data['lab']
                ):

                    if self.set_color in self.lab_data['lab'][camera_type]:

                        color_data = (
                            self.lab_data['lab'][camera_type][self.set_color]
                        )

                        min_color = color_data['min']
                        max_color = color_data['max']

                    else:

                        self.node.get_logger().error(
                            f"Color '{self.set_color}' no encontrado."
                        )

                        return result_image, None

                else:

                    self.node.get_logger().error(
                        "Estructura inválida en lab_data.yaml"
                    )

                    return result_image, None

            except KeyError as e:

                self.node.get_logger().error(
                    f"Error KeyError: {e}"
                )

                return result_image, None

        target_color = 0, min_color, max_color

        # Procesar cada ROI
        for roi in self.rois:

            blob = image[
                int(roi[0] * h):int(roi[1] * h),
                int(roi[2] * w):int(roi[3] * w)
            ]

            # Convertir RGB a LAB
            img_lab = cv2.cvtColor(blob, cv2.COLOR_RGB2LAB)

            # Suavizado Gaussiano
            img_blur = cv2.GaussianBlur(img_lab, (3, 3), 3)

            # Binarización
            mask = cv2.inRange(
                img_blur,
                tuple(target_color[1]),
                tuple(target_color[2])
            )

            # Erosión
            eroded = cv2.erode(
                mask,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            )

            # Dilatación
            dilated = cv2.dilate(
                eroded,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            )

            # Encontrar contornos
            contours = cv2.findContours(
                dilated,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_TC89_L1
            )[-2]

            # Obtener contorno más grande
            max_contour_area = self.get_area_max_contour(
                contours,
                30
            )

            if max_contour_area is not None:

                # Rectángulo mínimo
                rect = cv2.minAreaRect(max_contour_area[0])

                # Obtener esquinas
                box = np.intp(cv2.boxPoints(rect))

                for j in range(4):
                    box[j, 1] += int(roi[0] * h)

                # Dibujar rectángulo
                cv2.drawContours(
                    result_image,
                    [box],
                    -1,
                    (0, 255, 255),
                    2
                )

                # Obtener centro de la línea
                pt1_x, pt1_y = box[0, 0], box[0, 1]
                pt3_x, pt3_y = box[2, 0], box[2, 1]

                line_center_x = (pt1_x + pt3_x) / 2
                line_center_y = (pt1_y + pt3_y) / 2

                # Dibujar centro
                cv2.circle(
                    result_image,
                    (int(line_center_x), int(line_center_y)),
                    5,
                    (0, 0, 255),
                    -1
                )

                centroid_sum += line_center_x * roi[-1]

        # Verificar si se perdió la línea
        if centroid_sum == 0:

            self.lost_target_count += 1

            return result_image, None

        else:

            # Reiniciar contador
            self.lost_target_count = 0

        # Calcular centro ponderado
        center_pos = centroid_sum / self.weight_sum

        # Calcular ángulo de desviación
        deflection_angle = -math.atan(
            (center_pos - (w / 2.0)) / (h / 2.0)
        )

        return result_image, deflection_angle
class LineFollowingNode(Node):

    def __init__(self, name):

        rclpy.init()

        super().__init__(
            name,
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True
        )

        self.name = name

        self.set_callback = False
        self.is_running = False

        self.color_picker = None
        self.follower = None

        self.scan_angle = math.radians(40)

        # Controlador PID
        self.pid = pid.PID(0.005, 0.001, 0.0)

        self.empty = 0
        self.count = 0

        self.stop = False

        self.threshold = 0.5
        self.stop_threshold = 0.4

        self.lock = threading.RLock()

        self.image_sub = None
        self.lidar_sub = None

        self.image_height = None
        self.image_width = None

        self.bridge = CvBridge()

        self.image_queue = queue.Queue(2)

        # Cargar datos LAB
        self.lab_data = yaml_handle.get_yaml_data(
            yaml_handle.lab_file_path
        )

        self.lidar_type = os.environ.get('LIDAR_TYPE')
        self.machine_type = os.environ.get('MACHINE_TYPE')

        # Publicador para servos PWM
        self.pwm_pub = self.create_publisher(
            SetPWMServoState,
            'ros_robot_controller/pwm_servo/set_state',
            10
        )

        # Publicador de velocidad del robot
        self.mecanum_pub = self.create_publisher(
            Twist,
            '/controller/cmd_vel',
            1
        )

        # Publicador de imagen procesada
        self.result_publisher = self.create_publisher(
            Image,
            '~/image_result',
            1
        )

        # Servicios ROS
        self.create_service(
            Trigger,
            '~/enter',
            self.enter_srv_callback
        )

        self.create_service(
            Trigger,
            '~/exit',
            self.exit_srv_callback
        )

        self.create_service(
            SetBool,
            '~/set_running',
            self.set_running_srv_callback
        )

        self.create_service(
            SetPoint,
            '~/set_target_color',
            self.set_target_color_srv_callback
        )

        self.create_service(
            Trigger,
            '~/get_target_color',
            self.get_target_color_srv_callback
        )

        self.create_service(
            SetFloat64,
            '~/set_threshold',
            self.set_threshold_srv_callback
        )

        self.create_service(
            SetString,
            '~/set_large_model_target_color',
            self.set_large_model_target_color_srv_callback
        )

        # Heartbeat
        Heart(
            self,
            self.name + '/heartbeat',
            5,
            lambda _: self.exit_srv_callback(
                request=Trigger.Request(),
                response=Trigger.Response()
            )
        )

        self.debug = self.get_parameter('debug').value

        # Hilo para debug
        if self.debug:
            threading.Thread(
                target=self.main,
                daemon=True
            ).start()

        self.create_service(
            Trigger,
            '~/init_finish',
            self.get_node_state
        )

        self.get_logger().info(
            '\033[1;32m%s\033[0m' % 'start'
        )

        # Indica si el seguimiento fue iniciado por IA
        self.large_model_tracking = False

        # Temporizador de pérdida de objetivo
        self.target_lost_timer = None

        # Bandera de pérdida de objetivo
        self.target_lost = False

        # Suscripción para wakeup por voz
        self.wakeup_sub = self.create_subscription(
            Bool,
            '/vocal_detect/wakeup',
            self.wakeup_callback,
            1
        )

        # Obtener tipo de cámara
        self.camera_type = os.environ['DEPTH_CAMERA_TYPE']

    def pwm_controller(self, position_data):

        pwm_list = []

        msg = SetPWMServoState()

        msg.duration = 0.2

        for i in range(len(position_data)):

            pos = PWMServoState()

            pos.id = [i + 1]

            pos.position = [int(position_data[i])]

            pwm_list.append(pos)

        msg.state = pwm_list

        self.pwm_pub.publish(msg)

    def get_node_state(self, request, response):

        response.success = True

        return response

    def main(self):

        while True:

            try:

                image = self.image_queue.get(
                    block=True,
                    timeout=1
                )

            except queue.Empty:
                continue

            result = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow("result", result)

            if self.debug and not self.set_callback:

                self.set_callback = True

                # Evento del mouse
                cv2.setMouseCallback(
                    "result",
                    self.mouse_callback
                )

            k = cv2.waitKey(1)

            if k != -1:
                break

        self.mecanum_pub.publish(Twist())

        rclpy.shutdown()

    def mouse_callback(self, event, x, y, flags, param):

        if event == cv2.EVENT_LBUTTONDOWN:

            self.get_logger().info(
                "x:{} y{}".format(x, y)
            )

            msg = SetPoint.Request()

            if (
                self.image_height is not None
                and self.image_width is not None
            ):

                msg.data.x = x / self.image_width
                msg.data.y = y / self.image_height

                self.set_target_color_srv_callback(
                    msg,
                    SetPoint.Response()
                )
    def enter_srv_callback(self, request, response):

        self.get_logger().info(
            '\033[1;32m%s\033[0m' % "line following enter"
        )

        # Posicionar servos si no es ascamera
        if os.environ['DEPTH_CAMERA_TYPE'] != 'ascamera':

            self.pwm_controller([1850, 1500])

        with self.lock:

            self.stop = False
            self.is_running = False

            self.color_picker = None
            self.follower = None

            # Reiniciar PID
            self.pid = pid.PID(1.1, 0.0, 0.0)

            self.threshold = 0.5
            self.empty = 0

            # Reiniciar bandera IA
            self.large_model_tracking = False

            # Suscripción a cámara
            if self.image_sub is None:

                self.image_sub = self.create_subscription(
                    Image,
                    'ascamera/camera_publisher/rgb0/image',
                    self.image_callback,
                    1
                )

            # Suscripción a LiDAR
            if self.lidar_sub is None:

                qos = QoSProfile(
                    depth=1,
                    reliability=QoSReliabilityPolicy.BEST_EFFORT
                )

                self.lidar_sub = self.create_subscription(
                    LaserScan,
                    '/scan_raw',
                    self.lidar_callback,
                    qos
                )

            # Detener robot
            self.mecanum_pub.publish(Twist())

        response.success = True
        response.message = "enter"

        return response

    def exit_srv_callback(self, request, response):

        self.get_logger().info(
            '\033[1;32m%s\033[0m' % "line following exit"
        )

        try:

            # Eliminar suscripción de cámara
            if self.image_sub is not None:

                self.destroy_subscription(self.image_sub)

                self.image_sub = None

            # Eliminar suscripción de LiDAR
            if self.lidar_sub is not None:

                self.destroy_subscription(self.lidar_sub)

                self.lidar_sub = None

        except Exception as e:

            self.get_logger().error(str(e))

        with self.lock:

            self.is_running = False

            self.color_picker = None
            self.follower = None

            self.pid = pid.PID(0.00, 0.001, 0.0)

            self.threshold = 0.5

            # Detener robot
            self.mecanum_pub.publish(Twist())

            self.large_model_tracking = False

            # Cancelar temporizador
            if self.target_lost_timer is not None:

                self.target_lost_timer.cancel()

                self.target_lost_timer = None

        response.success = True
        response.message = "exit"

        return response

    def set_target_color_srv_callback(self, request, response):

        self.get_logger().info(
            '\033[1;32m%s\033[0m' % "set_target_color"
        )

        with self.lock:

            x, y = request.data.x, request.data.y

            self.follower = None

            # Cancelar selección de color
            if x == -1 and y == -1:

                self.color_picker = None

            else:

                # Activar selector de color
                self.color_picker = ColorPicker(
                    request.data,
                    5
                )

                self.mecanum_pub.publish(Twist())

        response.success = True
        response.message = "set_target_color"

        return response

    def get_target_color_srv_callback(self, request, response):

        self.get_logger().info(
            '\033[1;32m%s\033[0m' % "get_target_color"
        )

        response.success = False
        response.message = "get_target_color"

        with self.lock:

            if self.follower is not None:

                response.success = True

                rgb = self.follower.target_rgb

                response.message = "{},{},{}".format(
                    int(rgb[0]),
                    int(rgb[1]),
                    int(rgb[2])
                )

        return response

    def set_running_srv_callback(self, request, response):

        self.get_logger().info(
            '\033[1;32m%s\033[0m' % "set_running"
        )

        with self.lock:

            self.is_running = request.data

            self.empty = 0

            # Detener robot si se desactiva
            if not self.is_running:

                self.mecanum_pub.publish(Twist())

                if self.target_lost_timer is not None:

                    self.target_lost_timer.cancel()

                    self.target_lost_timer = None

        response.success = True
        response.message = "set_running"

        return response

    def set_threshold_srv_callback(self, request, response):

        self.get_logger().info(
            '\033[1;32m%s\033[0m' % "set threshold"
        )

        with self.lock:

            self.threshold = request.data

            response.success = True
            response.message = "set_threshold"

            return response

    # Servicio para seleccionar color predefinido
    def set_large_model_target_color_srv_callback(
        self,
        request,
        response
    ):

        self.get_logger().info(
            '\033[1;32m%s\033[0m'
            % "set_large_model_target_color"
        )

        with self.lock:

            color_name = request.data

            # Crear seguidor de línea
            self.follower = LineFollower(
                None,
                self,
                color_name
            )

            # Detener robot antes de iniciar
            self.mecanum_pub.publish(Twist())

            # Activado por IA
            self.large_model_tracking = True

            self.is_running = True

            self.get_logger().info(
                "Seguimiento iniciado por modelo IA"
            )

        response.success = True
        response.message = "set_large_model_target_color"

        return response
    def lidar_callback(self, lidar_data):

        # Calcular tamaño del escaneo LiDAR
        if self.lidar_type != 'G4':

            min_index = int(
                math.radians(MAX_SCAN_ANGLE / 2.0)
                / lidar_data.angle_increment
            )

            max_index = int(
                math.radians(MAX_SCAN_ANGLE / 2.0)
                / lidar_data.angle_increment
            )

            # Datos lado izquierdo
            left_ranges = lidar_data.ranges[:max_index]

            # Datos lado derecho
            right_ranges = lidar_data.ranges[::-1][:max_index]

        elif self.lidar_type == 'G4':

            min_index = int(
                math.radians((360 - MAX_SCAN_ANGLE) / 2.0)
                / lidar_data.angle_increment
            )

            max_index = int(
                math.radians(180)
                / lidar_data.angle_increment
            )

            left_ranges = lidar_data.ranges[
                min_index:max_index
            ][::-1]

            right_ranges = lidar_data.ranges[::-1][
                min_index:max_index
            ][::-1]

        # Obtener datos según el ángulo configurado
        angle = self.scan_angle / 2

        angle_index = int(
            angle / lidar_data.angle_increment + 0.50
        )

        left_range = np.array(left_ranges[:angle_index])
        right_range = np.array(right_ranges[:angle_index])

        left_nonzero = left_range.nonzero()
        right_nonzero = right_range.nonzero()

        left_nonan = np.isfinite(left_range[left_nonzero])
        right_nonan = np.isfinite(right_range[right_nonzero])

        # Distancias mínimas izquierda y derecha
        min_dist_left_ = left_range[left_nonzero][left_nonan]
        min_dist_right_ = right_range[right_nonzero][right_nonan]

        if (
            len(min_dist_left_) > 1
            and len(min_dist_right_) > 1
        ):

            min_dist_left = min_dist_left_.min()
            min_dist_right = min_dist_right_.min()

            # Detectar obstáculo
            if (
                min_dist_left < self.stop_threshold
                or min_dist_right < self.stop_threshold
            ):

                self.stop = True

            else:

                self.count += 1

                # Liberar bloqueo después de varios ciclos
                if self.count > 5:

                    self.count = 0

                    self.stop = False

    def image_callback(self, ros_image):

        # Convertir imagen ROS a OpenCV
        cv_image = self.bridge.imgmsg_to_cv2(
            ros_image,
            "rgb8"
        )

        rgb_image = np.array(
            cv_image,
            dtype=np.uint8
        )

        self.image_height, self.image_width = (
            rgb_image.shape[:2]
        )

        # Imagen para mostrar resultados
        result_image = np.copy(rgb_image)

        with self.lock:

            # Modo selección de color
            if self.color_picker is not None:

                try:

                    target_color, result_image = (
                        self.color_picker(
                            rgb_image,
                            result_image
                        )
                    )

                    # Color detectado
                    if target_color is not None:

                        self.color_picker = None

                        self.follower = LineFollower(
                            target_color,
                            self
                        )

                        self.get_logger().info(
                            "Color objetivo detectado: {}".format(
                                target_color
                            )
                        )

                except Exception as e:

                    self.get_logger().error(str(e))

            else:

                twist = Twist()

                # Velocidad lineal
                twist.linear.x = -0.2

                if self.follower is not None:

                    try:

                        # Ejecutar seguimiento de línea
                        result_image, deflection_angle = (
                            self.follower(
                                rgb_image,
                                result_image,
                                self.threshold
                            )
                        )

                        # No se detectó línea
                        if deflection_angle is None:

                            self.follower.lost_target_count += 1

                            # Si fue activado por IA
                            if (
                                self.large_model_tracking
                                and self.follower.lost_target_count >= 5
                                and not self.target_lost
                            ):

                                self.get_logger().warn(
                                    "Objetivo perdido, iniciando temporizador..."
                                )

                                self.start_stop_timer()

                        else:

                            # Reiniciar contador
                            self.follower.lost_target_count = 0

                            # Cancelar temporizador
                            if (
                                self.large_model_tracking
                                and self.target_lost_timer is not None
                                and self.target_lost_timer.is_alive()
                            ):

                                self.get_logger().info(
                                    "Objetivo recuperado"
                                )

                                self.target_lost_timer.cancel()
                                self.target_lost_timer = None
                                self.target_lost = False
    def set_running_srv_callback(self, request, response):
        self.get_logger().info('\033[1;32m%s\033[0m' % "set_running")

        with self.lock:
            self.is_running = request.data
            self.empty = 0

            if not self.is_running:
                self.mecanum_pub.publish(Twist())

                if self.target_lost_timer is not None:
                    self.target_lost_timer.cancel()
                    self.target_lost_timer = None

        response.success = True
        response.message = "set_running"
        return response

    def set_threshold_srv_callback(self, request, response):
        self.get_logger().info('\033[1;32m%s\033[0m' % "set threshold")

        with self.lock:
            self.threshold = request.data
            response.success = True
            response.message = "set_threshold"

            return response

    # Función de servicio para configurar colores predefinidos
    def set_large_model_target_color_srv_callback(self, request, response):
        self.get_logger().info('\033[1;32m%s\033[0m' % "set_large_model_target_color")

        with self.lock:
            color_name = request.data
            self.follower = LineFollower(None, self, color_name)

            self.mecanum_pub.publish(Twist())

            self.large_model_tracking = True
            self.is_running = True

            self.get_logger().info("Seguimiento de línea iniciado por el modelo grande")

        response.success = True
        response.message = "set_large_model_target_color"

        return response

    def lidar_callback(self, lidar_data):

        # Tamaño de datos = ángulo de escaneo / incremento angular por medición
        if self.lidar_type != 'G4':
            min_index = int(math.radians(MAX_SCAN_ANGLE / 2.0) / lidar_data.angle_increment)
            max_index = int(math.radians(MAX_SCAN_ANGLE / 2.0) / lidar_data.angle_increment)

            left_ranges = lidar_data.ranges[:max_index]   # Datos del lado izquierdo
            right_ranges = lidar_data.ranges[::-1][:max_index]  # Datos del lado derecho

        elif self.lidar_type == 'G4':
            min_index = int(math.radians((360 - MAX_SCAN_ANGLE) / 2.0) / lidar_data.angle_increment)
            max_index = int(math.radians(180) / lidar_data.angle_increment)

            left_ranges = lidar_data.ranges[min_index:max_index][::-1]
            right_ranges = lidar_data.ranges[::-1][min_index:max_index][::-1]

        # Obtener datos según la configuración
        angle = self.scan_angle / 2
        angle_index = int(angle / lidar_data.angle_increment + 0.50)

        left_range = np.array(left_ranges[:angle_index])
        right_range = np.array(right_ranges[:angle_index])

        left_nonzero = left_range.nonzero()
        right_nonzero = right_range.nonzero()

        left_nonan = np.isfinite(left_range[left_nonzero])
        right_nonan = np.isfinite(right_range[right_nonzero])

        # Obtener la distancia mínima izquierda y derecha
        min_dist_left_ = left_range[left_nonzero][left_nonan]
        min_dist_right_ = right_range[right_nonzero][right_nonan]

        if len(min_dist_left_) > 1 and len(min_dist_right_) > 1:

            min_dist_left = min_dist_left_.min()
            min_dist_right = min_dist_right_.min()

            if min_dist_left < self.stop_threshold or min_dist_right < self.stop_threshold:
                self.stop = True

            else:
                self.count += 1

                if self.count > 5:
                    self.count = 0
                    self.stop = False

    def image_callback(self, ros_image):

        cv_image = self.bridge.imgmsg_to_cv2(ros_image, "rgb8")

        rgb_image = np.array(cv_image, dtype=np.uint8)

        self.image_height, self.image_width = rgb_image.shape[:2]

        result_image = np.copy(rgb_image)

        with self.lock:

            # Si el selector de color está activo
            if self.color_picker is not None:

                try:
                    target_color, result_image = self.color_picker(rgb_image, result_image)

                    if target_color is not None:

                        self.color_picker = None

                        self.follower = LineFollower(target_color, self)

                        self.get_logger().info(
                            "Color objetivo configurado correctamente: {}".format(target_color)
                        )

                except Exception as e:
                    self.get_logger().error(str(e))

            else:

                twist = Twist()
                twist.linear.x = -0.2

                if self.follower is not None:

                    try:
                        # Ejecutar detección de línea
                        result_image, deflection_angle = self.follower(
                            rgb_image,
                            result_image,
                            self.threshold
                        )

                        # Manejo del estado de detección
                        if deflection_angle is None:

                            # No se detectó el objetivo
                            self.follower.lost_target_count += 1

                            # Si fue iniciado por el modelo grande
                            if (
                                self.large_model_tracking and
                                self.follower.lost_target_count >= 5 and
                                not self.target_lost
                            ):

                                self.get_logger().warn(
                                    "Objetivo perdido, iniciando temporizador de 5 segundos..."
                                )

                                # Iniciar temporizador
                                self.start_stop_timer()

                        else:

                            # Objetivo detectado nuevamente
                            self.follower.lost_target_count = 0

                            # Si el temporizador sigue activo
                            if (
                                self.large_model_tracking and
                                self.target_lost_timer is not None and
                                self.target_lost_timer.is_alive()
                            ):

                                self.get_logger().info(
                                    "Objetivo detectado nuevamente, cancelando temporizador"
                                )

                                self.target_lost_timer.cancel()
                                self.target_lost_timer = None
                                self.target_lost = False

                        # Lógica de control
                        if (
                            deflection_angle is not None and
                            self.is_running and
                            not self.stop and
                            not self.target_lost
                        ):

                            self.pid.update(deflection_angle)

                            if self.machine_type == 'MentorPi_Acker':

                                steering_angle = common.set_range(
                                    -self.pid.output,
                                    -math.radians(40),
                                    math.radians(40)
                                )

                                if steering_angle != 0:

                                    R = 0.145 / math.tan(steering_angle)

                                    twist.angular.z = twist.linear.x / R

                            else:

                                twist.angular.z = common.set_range(
                                    -self.pid.output,
                                    -1.0,
                                    1.0
                                )

                            self.mecanum_pub.publish(twist)

                        elif self.stop or self.target_lost:

                            self.mecanum_pub.publish(Twist())

                        else:

                            self.pid.clear()

                    except Exception as e:
                        self.get_logger().error(str(e))

        # Publicar resultado procesado
        if self.debug:

            if self.image_queue.full():

                # Si la cola está llena, eliminar la imagen más antigua
                self.image_queue.get()

                # Volver a eliminar otra imagen de la cola
                self.image_queue.get()

            self.image_queue.put(result_image)

        else:

            self.result_publisher.publish(
                self.bridge.cv2_to_imgmsg(result_image, "rgb8")
            )

    def start_stop_timer(self):
        """Inicia un temporizador de 5 segundos para detener el robot"""

        if self.target_lost_timer is None:

            self.target_lost_timer = threading.Timer(
                5.0,
                self.stop_after_lose
            )

            self.target_lost_timer.start()

            self.target_lost = True

            self.get_logger().warn(
                "Temporizador de 5 segundos iniciado"
            )

    def stop_after_lose(self):
        """Acciones cuando el objetivo se pierde durante más de 5 segundos"""

        with self.lock:

            if self.large_model_tracking:

                self.get_logger().warn(
                    "Objetivo perdido por más de 5 segundos, deteniendo movimiento"
                )

                self.mecanum_pub.publish(Twist())

                self.is_running = False

                self.target_lost_timer = None

                self.target_lost = False

    def wakeup_callback(self, msg):
        """Función callback para el tópico /vocal_detect/wakeup"""

        if msg.data:

            self.get_logger().info(
                "Wake-up detectado, saliendo del seguimiento del modelo grande."
            )

            with self.lock:

                if self.large_model_tracking:

                    self.large_model_tracking = False

                    self.is_running = False

                    # Detener el robot
                    self.mecanum_pub.publish(Twist())

                    if self.target_lost_timer is not None:

                        self.target_lost_timer.cancel()

                        self.target_lost_timer = None

                    self.follower = None

                    self.get_logger().info(
                        "Seguimiento del modelo grande detenido."
                    )

def main():

    node = LineFollowingNode('line_following')

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == "__main__":
    main()
            