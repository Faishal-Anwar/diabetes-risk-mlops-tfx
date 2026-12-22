FROM tensorflow/serving:2.15.1

COPY ./serving_model_dir /models/diabetes-prediction-model
COPY ./config /model_config

ENV MODEL_NAME=diabetes-prediction-model
ENV MODEL_BASE_PATH=/models
ENV MONITORING_CONFIG=/model_config/prometheus.config
ENV PORT=8080

EXPOSE 8080 8500

RUN printf '#!/bin/bash\nexec tensorflow_model_server \\\n  --port=8500 \\\n  --rest_api_port=${PORT} \\\n  --model_name=${MODEL_NAME} \\\n  --model_base_path=${MODEL_BASE_PATH}/${MODEL_NAME} \\\n  --monitoring_config_file=${MONITORING_CONFIG} \\\n  "$@"\n' > /usr/bin/tf_serving_entrypoint.sh \
    && chmod +x /usr/bin/tf_serving_entrypoint.sh
