import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from scipy.signal import hilbert, find_peaks


class YoYoVisualizer:
    def __init__(self, physics):
        self.physics = physics

    def plot_single_damped_oscillation(self, t, L, dLdt, theta, omega, energy_data):
        """Один главный график затухающих колебаний"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={'height_ratios': [2, 1]})

        # Верхний график: длина нити с затуханием
        ax1.plot(t, L, 'b-', linewidth=2.5, alpha=0.8, label='Длина нити L(t)')

        # Вычисление и отображение огибающей
        analytic_signal = hilbert(L - np.mean(L))
        amplitude_envelope = np.abs(analytic_signal)
        upper_env = np.mean(L) + amplitude_envelope
        lower_env = np.mean(L) - amplitude_envelope

        ax1.plot(t, upper_env, 'r--', linewidth=1.5, alpha=0.6, label='Экспоненциальная огибающая')
        ax1.plot(t, lower_env, 'r--', linewidth=1.5, alpha=0.6)
        ax1.fill_between(t, upper_env, lower_env, alpha=0.1, color='red', label='Область колебаний')

        # Аппроксимация экспоненциального затухания
        peaks, _ = find_peaks(L, distance=len(L) // 20, height=np.mean(L))
        if len(peaks) > 3:
            peak_values = L[peaks]
            peak_times = t[peaks]

            # Экспоненциальная аппроксимация огибающей
            log_peaks = np.log(peak_values - np.mean(L) + 1e-10)
            coeffs = np.polyfit(peak_times, log_peaks, 1)
            beta = -coeffs[0]  # Коэффициент затухания

            # Рисуем идеальную экспоненту
            t_fine = np.linspace(0, t[-1], 500)
            exp_env = np.mean(L) + (L[0] - np.mean(L)) * np.exp(-beta * t_fine)
            ax1.plot(t_fine, exp_env, 'g-.', linewidth=1, alpha=0.5,
                     label=f'exp(-{beta:.3f}t)')
            ax1.plot(t_fine, 2 * np.mean(L) - exp_env, 'g-.', linewidth=1, alpha=0.5)

            # Разметка амплитуд
            for i, peak in enumerate(peaks[:min(4, len(peaks))]):
                ax1.annotate(f'A{i + 1}', xy=(t[peak], L[peak]),
                             xytext=(0, 10), textcoords='offset points',
                             ha='center', fontsize=10, color='darkgreen',
                             arrowprops=dict(arrowstyle='->', color='darkgreen', alpha=0.7))

        ax1.set_xlabel('Время, t (с)', fontsize=14)
        ax1.set_ylabel('Длина нити, L (м)', fontsize=14)
        ax1.set_title('Затухающие колебания йо-йо',
                      fontsize=16, fontweight='bold', pad=20)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='upper right', fontsize=11)
        ax1.set_ylim(min(L) * 1.1, max(L) * 1.1)

        # Информационная панель
        amplitude = (np.max(L) - np.min(L)) / 2
        mean_L = np.mean(L)
        info_text = (
            f"Параметры затухающих колебаний:\n"
            f"• Начальная амплитуда: {amplitude:.3f} м\n"
            f"• Средняя длина: {mean_L:.3f} м\n"
            f"• Колебаний: {len(peaks)}\n"
            f"• Коэф. затухания β: {self.physics.beta:.3f} 1/с"
        )

        ax1.text(0.02, 0.98, info_text, transform=ax1.transAxes,
                 verticalalignment='top', fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

        # Нижний график: энергия и скорости
        ax2.plot(t, energy_data['total'], 'k-', linewidth=2, label='Полная энергия E(t)')

        # Экспоненциальная аппроксимация затухания энергии
        if np.max(energy_data['total']) > 0:
            if np.all(energy_data['total'] > 0):
                log_energy = np.log(energy_data['total'] + 1e-10)
            else:
                # Если есть отрицательные значения, используем абсолютные значения
                log_energy = np.log(np.abs(energy_data['total']) + 1e-10)
            coeffs_energy = np.polyfit(t, log_energy, 1)
            exp_fit_energy = np.exp(np.polyval(coeffs_energy, t))
            ax2.plot(t, exp_fit_energy, 'r--', linewidth=1.5, alpha=0.7,
                     label=f'Эксп. аппроксимация')

        # Скорости на второстепенной оси
        ax2_twin = ax2.twinx()
        ax2_twin.plot(t, dLdt, 'orange', linewidth=1.5, alpha=0.6, label='Скорость нити')
        ax2_twin.plot(t, omega * 0.05, 'green', linewidth=1.5, alpha=0.4,
                      linestyle=':', label='Угл. скорость (×0.05)')
        ax2_twin.set_ylabel('Скорость (м/с)', fontsize=12, color='orange')
        ax2_twin.tick_params(axis='y', labelcolor='orange')

        ax2.set_xlabel('Время, t (с)', fontsize=14)
        ax2.set_ylabel('Энергия, E (Дж)', fontsize=14)
        ax2.set_title('Затухание энергии и изменение скоростей', fontsize=14, pad=15)
        ax2.grid(True, alpha=0.3, linestyle='--')

        # Объединяем легенды
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

        # Расчет и отображение времени релаксации
        if 'beta' in locals():
            tau = 1 / beta  # Время релаксации
            ax2.axvline(x=tau, color='purple', linestyle=':', alpha=0.5,
                        label=f'τ = {tau:.2f} с')
            ax2.text(tau + 0.1, np.max(energy_data['total']) * 0.8,
                     f'Время релаксации\nτ = {tau:.2f} с',
                     fontsize=9, color='purple')

        plt.tight_layout()
        return fig

    def plot_complete_damped_analysis(self, t, L, dLdt, theta, omega, energy_data):
        """Полный анализ затухающих колебаний"""
        fig = plt.figure(figsize=(15, 12))

        # 1. Основные затухающие колебания
        ax1 = plt.subplot(3, 2, 1)
        ax1.plot(t, L, 'b-', linewidth=2, alpha=0.8)

        # Огибающая
        analytic_signal = hilbert(L - np.mean(L))
        amplitude_envelope = np.abs(analytic_signal)
        ax1.plot(t, np.mean(L) + amplitude_envelope, 'r--', alpha=0.5)
        ax1.plot(t, np.mean(L) - amplitude_envelope, 'r--', alpha=0.5)

        ax1.set_xlabel('Время (с)')
        ax1.set_ylabel('Длина L (м)')
        ax1.set_title('Затухающие колебания длины нити')
        ax1.grid(True, alpha=0.3)

        # 2. Логарифмический декремент
        ax2 = plt.subplot(3, 2, 2)
        peaks, _ = find_peaks(L, distance=len(L) // 20)
        if len(peaks) > 3:
            peak_values = L[peaks]
            peak_times = t[peaks]
            log_amplitudes = np.log(np.abs(peak_values - np.mean(L)) + 1e-10)

            ax2.scatter(peak_times, log_amplitudes, color='green', s=40, alpha=0.7)

            # Линейная аппроксимация
            coeffs = np.polyfit(peak_times, log_amplitudes, 1)
            linear_fit = np.polyval(coeffs, peak_times)
            ax2.plot(peak_times, linear_fit, 'r-', linewidth=1.5,
                     label=f'β = {-coeffs[0]:.3f} 1/с')

            ax2.legend()
            ax2.set_xlabel('Время (с)')
            ax2.set_ylabel('ln(A)')
            ax2.set_title('Логарифмический декремент затухания')
            ax2.grid(True, alpha=0.3)

        # 3. Фазовая плоскость (спираль затухания)
        ax3 = plt.subplot(3, 2, 3)
        ax3.plot(L, dLdt, 'purple', linewidth=1, alpha=0.7)
        ax3.scatter(L[0], dLdt[0], color='green', s=80, label='Начало', zorder=5)
        ax3.scatter(L[-1], dLdt[-1], color='red', s=80, label='Конец', zorder=5)

        # Стрелки направления
        n_arrows = min(8, len(L) // 15)
        if n_arrows > 0:
            step = len(L) // n_arrows
            for i in range(0, len(L) - step, step):
                dx = L[i + step] - L[i]
                dy = dLdt[i + step] - dLdt[i]
                ax3.arrow(L[i], dLdt[i], dx * 0.7, dy * 0.7,
                          head_width=0.003, head_length=0.005,
                          fc='orange', ec='orange', alpha=0.5)

        ax3.set_xlabel('Длина L (м)')
        ax3.set_ylabel('Скорость dL/dt (м/с)')
        ax3.set_title('Фазовая траектория (спираль затухания)')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # 4. Затухание энергии
        ax4 = plt.subplot(3, 2, 4)
        ax4.plot(t, energy_data['total'], 'k-', linewidth=2, label='Полная')
        ax4.plot(t, energy_data['kinetic_translational'], 'r--', alpha=0.6, label='Кин. пост.')
        ax4.plot(t, energy_data['kinetic_rotational'], 'g--', alpha=0.6, label='Кин. вр.')
        ax4.plot(t, energy_data['potential'], 'b--', alpha=0.6, label='Потенц.')

        ax4.set_xlabel('Время (с)')
        ax4.set_ylabel('Энергия (Дж)')
        ax4.set_title('Распределение и затухание энергии')
        ax4.grid(True, alpha=0.3)
        ax4.legend(fontsize=9)

        # 5. Спектральный анализ
        ax5 = plt.subplot(3, 2, 5)
        if len(L) > 10:
            # Вычитаем среднее и применяем окно
            signal = L - np.mean(L)
            window = np.hanning(len(signal))
            signal_windowed = signal * window

            # БПФ
            n = len(signal)
            freq = np.fft.rfftfreq(n, d=t[1] - t[0])
            fft_vals = np.abs(np.fft.rfft(signal_windowed)) / n

            # Находим основную частоту
            mask = freq > 0.1  # Игнорируем очень низкие частоты
            if np.any(mask):
                main_freq_idx = np.argmax(fft_vals[mask])
                main_freq = freq[mask][main_freq_idx]

                ax5.plot(freq[mask], fft_vals[mask], 'b-', linewidth=1.5)
                ax5.axvline(x=main_freq, color='red', linestyle='--', alpha=0.7,
                            label=f'Основная частота: {main_freq:.2f} Гц')
                ax5.legend()
                ax5.set_xlabel('Частота (Гц)')
                ax5.set_ylabel('Амплитуда')
                ax5.set_title('Спектр колебаний')
                ax5.grid(True, alpha=0.3)
                ax5.set_xlim(0, min(10, freq[-1]))

        # 6. Зависимость амплитуды от времени
        ax6 = plt.subplot(3, 2, 6)
        if len(peaks) > 2:
            peak_amplitudes = np.abs(peak_values - np.mean(L))
            ax6.scatter(peak_times, peak_amplitudes, color='blue', s=40, alpha=0.7,
                        label='Амплитуды пиков')

            # Экспоненциальная аппроксимация
            log_amps = np.log(peak_amplitudes + 1e-10)
            coeffs_amp = np.polyfit(peak_times, log_amps, 1)
            exp_fit_amp = np.exp(np.polyval(coeffs_amp, peak_times))
            ax6.plot(peak_times, exp_fit_amp, 'r-', linewidth=1.5,
                     label=f'exp(-{abs(coeffs_amp[0]):.3f}t)')

            ax6.set_xlabel('Время (с)')
            ax6.set_ylabel('Амплитуда (м)')
            ax6.set_title('Затухание амплитуды')
            ax6.grid(True, alpha=0.3)
            ax6.legend()

        plt.suptitle('Полный анализ затухающих колебаний йо-йо', fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig

    def create_damped_animation(self, t, L, theta, omega, filename='yoyo_damped.gif'):
        """Создание анимации затухающих колебаний"""
        fig, ax = plt.subplots(figsize=(10, 8))

        # Фиксированные координаты
        yoyo_center_x = 0
        yoyo_center_y = 0
        hand_height = 2.0

        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1, 2.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x (м)')
        ax.set_ylabel('y (м)')
        ax.set_title('Йо-Йо: затухающие колебания', fontsize=14)

        # Элементы анимации
        hand, = ax.plot([0], [hand_height], 'ro', markersize=12, markerfacecolor='red',
                        markeredgecolor='darkred', label='Рука')

        string_line, = ax.plot([], [], 'brown', linewidth=3, alpha=0.8, label='Нить')

        yo_yo_disk = patches.Circle((yoyo_center_x, yoyo_center_y), self.physics.R,
                                    fill=True, facecolor='lightblue',
                                    edgecolor='blue', linewidth=3, label='Йо-йо')
        ax.add_patch(yo_yo_disk)

        axle_length = self.physics.R * 0.6
        axle = patches.Rectangle((0, 0), axle_length, 0,
                                 fill=False, edgecolor='red', linewidth=4)
        ax.add_patch(axle)

        marker, = ax.plot([], [], 'o', markersize=8, markerfacecolor='gold',
                          markeredgecolor='orange', linewidth=2, label='Маркер')

        loop_radius = 0.05
        string_loop = patches.Circle((0, 0), loop_radius, fill=False,
                                     edgecolor='brown', linewidth=2, linestyle='--', alpha=0.7)
        ax.add_patch(string_loop)

        # График затухания в реальном времени
        time_plot = ax.inset_axes([0.65, 0.65, 0.3, 0.25])
        time_plot.set_title('Длина нити L(t)')
        time_plot.set_xlabel('Время (с)')
        time_plot.set_ylabel('L (м)')
        time_plot.grid(True, alpha=0.3)
        real_time_plot, = time_plot.plot([], [], 'b-', linewidth=1.5, alpha=0.7)
        current_point, = time_plot.plot([], [], 'ro', markersize=6)

        # Огибающая на графике
        analytic_signal = hilbert(L - np.mean(L))
        amplitude_envelope = np.abs(analytic_signal)
        upper_env_plot, = time_plot.plot([], [], 'r--', linewidth=1, alpha=0.5)
        lower_env_plot, = time_plot.plot([], [], 'r--', linewidth=1, alpha=0.5)

        info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, verticalalignment='top',
                            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
                            fontsize=10)

        ax.legend(loc='upper right', fontsize=9)

        def init():
            string_line.set_data([], [])
            axle.set_xy((-axle_length / 2, yoyo_center_y))
            marker.set_data([], [])
            string_loop.center = (0, 0)
            real_time_plot.set_data([], [])
            current_point.set_data([], [])
            upper_env_plot.set_data([], [])
            lower_env_plot.set_data([], [])
            info_text.set_text('')
            return (string_line, axle, marker, string_loop,
                    real_time_plot, current_point, upper_env_plot, lower_env_plot, info_text)

        def animate(frame):
            current_L = L[frame]
            current_theta = theta[frame]
            current_omega = omega[frame]
            current_t = t[frame]

            # Затухающая амплитуда с учетом времени
            decay = np.exp(-self.physics.beta * current_t)
            loop_offset = min(current_L * 0.8 * decay, 1.0)

            # Координаты петли
            loop_y = yoyo_center_y - loop_offset

            # Обновляем петлю
            string_loop.center = (0, loop_y)
            string_loop.set_radius(loop_radius * (1 + current_L * 0.5 * decay))

            # Нить
            string_line.set_data([0, 0], [hand_height, loop_y])

            # Вращение оси
            axle_angle = current_theta
            axle_x_start = -axle_length / 2 * np.cos(axle_angle)
            axle_y_start = -axle_length / 2 * np.sin(axle_angle)
            axle.set_xy((axle_x_start, yoyo_center_y + axle_y_start))
            axle.set_width(axle_length)
            axle.set_height(0)
            axle.set_angle(np.degrees(axle_angle))

            # Маркер
            marker_x = yoyo_center_x + self.physics.R * np.cos(current_theta)
            marker_y = yoyo_center_y + self.physics.R * np.sin(current_theta)
            marker.set_data([marker_x], [marker_y])

            # График в реальном времени
            real_time_plot.set_data(t[:frame + 1], L[:frame + 1])
            current_point.set_data([current_t], [current_L])

            # Огибающая на графике
            if frame > 10:
                upper_env_plot.set_data(t[:frame + 1], np.mean(L[:frame + 1]) + amplitude_envelope[:frame + 1])
                lower_env_plot.set_data(t[:frame + 1], np.mean(L[:frame + 1]) - amplitude_envelope[:frame + 1])

            time_plot.set_xlim(0, max(t[frame], 1))
            time_plot.set_ylim(min(L[:frame + 1]) * 0.9, max(L[:frame + 1]) * 1.1)

            # Информация
            info = (f'Время: {current_t:.2f} с\n'
                    f'Длина нити: {current_L:.3f} м\n'
                    f'Затухание: {decay:.3f}\n'
                    f'β = {self.physics.beta:.3f} 1/с\n'
                    f'τ = {1 / self.physics.beta:.2f} с')
            info_text.set_text(info)

            return (string_line, axle, marker, string_loop,
                    real_time_plot, current_point, upper_env_plot, lower_env_plot, info_text)

        # Количество кадров
        n_frames = min(150, len(t))
        frame_indices = np.linspace(0, len(t) - 1, n_frames, dtype=int)

        anim = FuncAnimation(fig, animate, frames=frame_indices,
                             init_func=init, interval=50, blit=True, repeat=True)

        # Сохраняем анимацию
        try:
            anim.save(filename, writer='pillow', fps=15, dpi=120)
            print(f"Анимация сохранена как '{filename}'")
        except Exception as e:
            print(f"Ошибка при сохранении анимации: {e}")

        print("Анимация запущена! Закройте окно для продолжения...")
        plt.tight_layout()
        plt.show()

        return anim