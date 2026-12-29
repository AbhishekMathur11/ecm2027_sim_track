FROM python:3.12-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir grpcio==1.85.3 protobuf==7.36.2 numpy==2.3.1 scipy \
 && python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY robofinals/__init__.py robofinals/__init__.py
COPY robofinals/distributed/chamber_schema.py robofinals/distributed/grpc_policy.py robofinals/distributed/policy_v1_pb2.py robofinals/distributed/
COPY examples/policy_docker/example_policy.py examples/policy_docker/example_policy.py
COPY my_policy/ my_policy/
ENTRYPOINT ["python", "-u", "/app/my_policy/run.py"]
