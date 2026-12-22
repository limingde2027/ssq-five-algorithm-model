# 历史数据目录

请将双色球历史数据文件上传到本目录，文件名必须为 `ssq-history.csv`。

CSV必需字段：
`issue, draw_date, red_01, red_02, red_03, red_04, red_05, red_06, blue`

日期格式可被 pandas 识别；红球为1–33且每期不重复，蓝球为1–16。至少需要300期。
