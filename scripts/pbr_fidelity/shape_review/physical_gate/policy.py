"""Common final acceptance contract for reports of actual recomposed materials."""
def qualifies(stages,views):
 views=set(views);names={'gana','pierde','color_peor3','detalle_peor3'}
 if not {'front','left','back','right'}<=views<= {'front','left','back','right','top','bottom'}:return False
 if not isinstance(stages,dict) or set(stages)!={'nativa','intermedia','alterna'}:return False
 for stage,table in stages.items():
  if not isinstance(table,dict) or set(table)!=views:return False
  for row in table.values():
   if not isinstance(row,dict) or not names<=row.keys() or any(type(row[k]) is not int or row[k]<0 for k in names):return False
   if any(row[k] for k in ('pierde','color_peor3','detalle_peor3')):return False
  if stage!='alterna' and not any(row['gana'] for row in table.values()):return False
 return True
