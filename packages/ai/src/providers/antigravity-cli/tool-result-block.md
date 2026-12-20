{% if whole %}{% if capped %}Output{% else %}Full output{% endif %}{% else %}Images{% endif %} returned by `{{ toolName }}`{% if isError %} (failed){% endif %}:
<tool_result name={{ toolName | tojson }}>
