import numpy as np
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(page_title="Linear Regression Learning Lab", layout="wide")


def generate_dataset(kind, n_samples, true_m, true_b, noise_std, outlier_fraction, outlier_scale, seed):
	rng = np.random.default_rng(seed)
	x = np.linspace(-10, 10, n_samples)
	y_clean = true_m * x + true_b

	if kind == "Clean":
		noise = np.zeros_like(x)
	elif kind == "Noisy":
		noise = rng.normal(0, noise_std, size=n_samples)
	else:
		noise = rng.normal(0, noise_std * 0.6, size=n_samples)

	y = y_clean + noise
	outlier_mask = np.zeros(n_samples, dtype=bool)

	if outlier_fraction > 0:
		count = max(1, int(outlier_fraction * n_samples))
		outlier_idx = rng.choice(n_samples, size=count, replace=False)
		y[outlier_idx] += rng.normal(0, outlier_scale, size=count)
		outlier_mask[outlier_idx] = True

	return x, y, y_clean, outlier_mask


def mse_loss(y_true, y_pred):
	return float(np.mean((y_true - y_pred) ** 2))


def gradient_descent_path(x, y, m0, b0, lr, steps):
	n = len(x)
	m = float(m0)
	b = float(b0)

	history = []
	losses = []

	for i in range(steps + 1):
		y_pred = m * x + b
		error = y_pred - y
		loss = np.mean(error**2)
		history.append((i, m, b))
		losses.append(float(loss))

		dm = (2 / n) * np.sum(error * x)
		db = (2 / n) * np.sum(error)
		m -= lr * dm
		b -= lr * db

	return np.array(history), np.array(losses)


def fit_closed_form(x, y):
	m, b = np.polyfit(x, y, 1)
	return float(m), float(b)


st.title("Linear Regression: Interactive Learning Studio")
st.caption("See how line fitting, MSE, loss landscapes, and gradient descent work together.")

with st.sidebar:
	st.header("Controls")
	dataset_kind = st.selectbox("Dataset", ["Clean", "Noisy", "Custom"])
	n_samples = st.slider("Number of points", 20, 300, 80, 5)
	true_m = st.slider("Ground-truth slope", -5.0, 5.0, 1.8, 0.1)
	true_b = st.slider("Ground-truth intercept", -10.0, 10.0, 2.0, 0.2)
	noise_std = st.slider("Noise level", 0.0, 8.0, 2.0, 0.1)
	add_outliers = st.toggle("Inject outliers", value=False)
	outlier_fraction = st.slider("Outlier fraction", 0.0, 0.3, 0.08, 0.01)
	outlier_scale = st.slider("Outlier magnitude", 1.0, 30.0, 12.0, 0.5)
	seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

	st.divider()
	st.subheader("Manual Line")
	manual_m = st.slider("Line slope (m)", -6.0, 6.0, 0.5, 0.05)
	manual_b = st.slider("Line intercept (b)", -12.0, 12.0, 0.0, 0.1)
	show_candidates = st.toggle("Show candidate lines", value=True)

	st.divider()
	st.subheader("Gradient Descent")
	gd_m0 = st.slider("Start slope", -6.0, 6.0, -4.0, 0.1)
	gd_b0 = st.slider("Start intercept", -12.0, 12.0, 8.0, 0.1)
	lr = st.slider("Learning rate", 0.0001, 0.3, 0.03, 0.0001, format="%.4f")
	gd_steps = st.slider("Iterations", 10, 400, 120, 5)

outlier_frac_active = outlier_fraction if add_outliers else 0.0
x, y, y_clean, outlier_mask = generate_dataset(
	dataset_kind,
	n_samples,
	true_m,
	true_b,
	noise_std,
	outlier_frac_active,
	outlier_scale,
	int(seed),
)

y_manual = manual_m * x + manual_b
manual_mse = mse_loss(y, y_manual)

m_min = min(true_m, manual_m, gd_m0) - 3
m_max = max(true_m, manual_m, gd_m0) + 3
b_min = min(true_b, manual_b, gd_b0) - 6
b_max = max(true_b, manual_b, gd_b0) + 6

m_grid = np.linspace(m_min, m_max, 80)
b_grid = np.linspace(b_min, b_max, 80)
M, B = np.meshgrid(m_grid, b_grid)
errors = (M[:, :, None] * x[None, None, :] + B[:, :, None]) - y[None, None, :]
J = np.mean(errors**2, axis=2)

history, losses = gradient_descent_path(x, y, gd_m0, gd_b0, lr, gd_steps)
view_step = st.slider("View gradient descent step", 0, gd_steps, min(20, gd_steps), 1)
step_m = float(history[view_step, 1])
step_b = float(history[view_step, 2])

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
	[
		"1) Data & Line Fit",
		"2) Error / MSE",
		"3) Loss Surface",
		"4) Gradient Descent",
		"5) Learning Rate",
		"6) Noise & Outliers",
	]
)

with tab1:
	st.markdown("Linear regression searches for a line y = mx + b that best explains the data points.")
	st.markdown("Use the sliders to manually move the line and observe how fit quality changes.")
	st.info("Key takeaway: the model learns by adjusting slope and intercept, not by moving points.")

	fig = go.Figure()
	fig.add_trace(
		go.Scatter(x=x, y=y, mode="markers", name="Data", marker=dict(size=7, color="#1f77b4"))
	)
	fig.add_trace(
		go.Scatter(x=x, y=y_manual, mode="lines", name="Manual line", line=dict(color="#d62728", width=3))
	)

	if show_candidates:
		candidates = [(manual_m + 0.8, manual_b - 1.5), (manual_m - 1.0, manual_b + 2.0), (true_m, true_b)]
		for idx, (cm, cb) in enumerate(candidates, 1):
			fig.add_trace(
				go.Scatter(
					x=x,
					y=cm * x + cb,
					mode="lines",
					name=f"Candidate {idx}",
					line=dict(width=1, dash="dash"),
					opacity=0.7,
				)
			)

	fig.update_layout(height=500, xaxis_title="X", yaxis_title="y", margin=dict(l=20, r=20, t=30, b=20))
	st.plotly_chart(fig, use_container_width=True)
	st.metric("Current MSE (manual line)", f"{manual_mse:.4f}")

with tab2:
	st.markdown("Residuals are vertical distances between each point and the predicted line.")
	st.markdown("MSE squares these residuals, so larger errors are penalized much more strongly.")
	st.info("Key takeaway: reducing a few very large errors can drastically drop total loss.")

	fig = go.Figure()
	fig.add_trace(
		go.Scatter(x=x, y=y, mode="markers", name="Data", marker=dict(size=7, color="#1f77b4"))
	)
	fig.add_trace(
		go.Scatter(x=x, y=y_manual, mode="lines", name="Prediction", line=dict(color="#d62728", width=3))
	)

	residual_abs = np.abs(y - y_manual)
	threshold = np.quantile(residual_abs, 0.8)
	for xi, yi, yp, r in zip(x, y, y_manual, residual_abs):
		color = "#ff7f0e" if r > threshold else "rgba(100,100,100,0.35)"
		width = 2 if r > threshold else 1
		fig.add_shape(type="line", x0=xi, y0=yi, x1=xi, y1=yp, line=dict(color=color, width=width))

	fig.update_layout(height=520, xaxis_title="X", yaxis_title="y", margin=dict(l=20, r=20, t=30, b=20))
	st.plotly_chart(fig, use_container_width=True)

	col1, col2, col3 = st.columns(3)
	col1.metric("MSE", f"{manual_mse:.4f}")
	col2.metric("Mean |Residual|", f"{np.mean(np.abs(y - y_manual)):.4f}")
	col3.metric("Max |Residual|", f"{np.max(np.abs(y - y_manual)):.4f}")

with tab3:
	st.markdown("Loss is a surface J(m, b): every slope/intercept pair maps to one error value.")
	st.markdown("The minimum basin indicates the best parameters for this dataset.")
	st.info("Key takeaway: gradient descent navigates this landscape to approach the global minimum.")

	col1, col2 = st.columns(2)
	with col1:
		contour = go.Figure(
			data=[
				go.Contour(
					x=m_grid,
					y=b_grid,
					z=J,
					colorscale="Viridis",
					contours=dict(showlabels=True),
					colorbar=dict(title="Loss"),
				)
			]
		)
		contour.add_trace(
			go.Scatter(
				x=[manual_m, step_m],
				y=[manual_b, step_b],
				mode="markers+text",
				text=["Manual", "GD step"],
				textposition="top center",
				marker=dict(size=11, color=["#d62728", "#ff7f0e"]),
				name="Current points",
			)
		)
		contour.update_layout(height=450, xaxis_title="Slope (m)", yaxis_title="Intercept (b)")
		st.plotly_chart(contour, use_container_width=True)

	with col2:
		surface = go.Figure(
			data=[
				go.Surface(x=M, y=B, z=J, colorscale="Viridis", showscale=False, opacity=0.9)
			]
		)
		surface.update_layout(
			height=450,
			scene=dict(xaxis_title="m", yaxis_title="b", zaxis_title="Loss"),
			margin=dict(l=10, r=10, t=30, b=10),
		)
		st.plotly_chart(surface, use_container_width=True)

with tab4:
	st.markdown("Gradient descent updates parameters in the opposite direction of the gradient.")
	st.markdown("Each step should reduce loss when the learning rate is suitable.")
	st.info("Key takeaway: the optimization path is a trajectory over (m, b) toward lower loss.")

	gd_contour = go.Figure(
		data=[
			go.Contour(x=m_grid, y=b_grid, z=J, colorscale="Cividis", opacity=0.9, showscale=False)
		]
	)
	gd_contour.add_trace(
		go.Scatter(
			x=history[: view_step + 1, 1],
			y=history[: view_step + 1, 2],
			mode="lines+markers",
			marker=dict(size=5, color="#ff4b4b"),
			line=dict(width=2, color="#ff4b4b"),
			name="GD path",
		)
	)
	gd_contour.update_layout(height=500, xaxis_title="m", yaxis_title="b")
	st.plotly_chart(gd_contour, use_container_width=True)

	col1, col2, col3 = st.columns(3)
	col1.metric("Initial loss", f"{losses[0]:.4f}")
	col2.metric("Loss at viewed step", f"{losses[view_step]:.4f}")
	col3.metric("Final loss", f"{losses[-1]:.4f}")

	preview_rows = min(12, len(history))
	st.dataframe(
		{
			"iteration": history[:preview_rows, 0].astype(int),
			"m": np.round(history[:preview_rows, 1], 4),
			"b": np.round(history[:preview_rows, 2], 4),
			"loss": np.round(losses[:preview_rows], 4),
		},
		use_container_width=True,
		hide_index=True,
	)

with tab5:
	st.markdown("Learning rate controls the optimization step size.")
	st.markdown("Too small means slow learning, too large can overshoot and diverge.")
	st.info("Key takeaway: stable and fast training requires a balanced learning rate.")

	rate_candidates = [lr * 0.2, lr, lr * 3]
	rate_labels = ["Small", "Baseline", "Large"]
	rate_fig = go.Figure()

	for label, rate_value in zip(rate_labels, rate_candidates):
		_, l_hist = gradient_descent_path(x, y, gd_m0, gd_b0, float(rate_value), gd_steps)
		clipped = np.clip(l_hist, 0, np.percentile(l_hist, 98) * 1.2)
		rate_fig.add_trace(
			go.Scatter(
				x=np.arange(len(clipped)),
				y=clipped,
				mode="lines",
				name=f"{label} ({rate_value:.4f})",
			)
		)

	rate_fig.update_layout(height=460, xaxis_title="Iteration", yaxis_title="Loss", margin=dict(l=20, r=20, t=30, b=20))
	st.plotly_chart(rate_fig, use_container_width=True)

with tab6:
	st.markdown("Real datasets include noise and occasional outliers.")
	st.markdown("Because MSE squares errors, outliers can strongly pull the fitted line.")
	st.info("Key takeaway: line estimates can shift significantly when a few extreme points appear.")

	rng = np.random.default_rng(int(seed))
	x_comp = np.linspace(-10, 10, n_samples)
	y_clean_comp = true_m * x_comp + true_b
	y_noisy_comp = y_clean_comp + rng.normal(0, max(noise_std, 0.1), n_samples)

	outlier_count = max(1, int(outlier_fraction * n_samples))
	outlier_idx = rng.choice(n_samples, outlier_count, replace=False)
	y_outlier_comp = y_noisy_comp.copy()
	y_outlier_comp[outlier_idx] += rng.normal(0, outlier_scale, outlier_count)

	m_clean_fit, b_clean_fit = fit_closed_form(x_comp, y_noisy_comp)
	m_out_fit, b_out_fit = fit_closed_form(x_comp, y_outlier_comp)

	fig = go.Figure()
	fig.add_trace(
		go.Scatter(x=x_comp, y=y_noisy_comp, mode="markers", name="Noisy points", marker=dict(color="#1f77b4", size=6))
	)
	fig.add_trace(
		go.Scatter(x=x_comp, y=y_outlier_comp, mode="markers", name="With outliers", marker=dict(color="#d62728", size=6, symbol="diamond"))
	)
	fig.add_trace(
		go.Scatter(x=x_comp, y=m_clean_fit * x_comp + b_clean_fit, mode="lines", name="Fit without outliers", line=dict(color="#2ca02c", width=3))
	)
	fig.add_trace(
		go.Scatter(x=x_comp, y=m_out_fit * x_comp + b_out_fit, mode="lines", name="Fit with outliers", line=dict(color="#ff7f0e", width=3))
	)
	fig.update_layout(height=500, xaxis_title="X", yaxis_title="y", margin=dict(l=20, r=20, t=30, b=20))
	st.plotly_chart(fig, use_container_width=True)

	c1, c2, c3 = st.columns(3)
	c1.metric("Slope shift", f"{(m_out_fit - m_clean_fit):.4f}")
	c2.metric("Intercept shift", f"{(b_out_fit - b_clean_fit):.4f}")
	c3.metric("Outliers used", f"{outlier_count}")
